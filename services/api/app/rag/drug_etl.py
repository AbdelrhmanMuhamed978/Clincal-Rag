"""Read-only SQLite extraction for the 7 decrypted drug databases.

All functions take an already-open read-only ``sqlite3.Connection`` and return
plain dicts; they never write to the source files and never touch MongoDB, so
they are unit-testable without any services. ``scripts/ingest_drug_dbs.py``
adds the licensed CLI + Mongo persistence around these functions.

Hard rules encoded here:
- GBX ``persons`` / ``favorites`` / ``history`` are never read.
- MRD joins ``mart_field.document_id = mart_document_shortened.mart_id`` (NOT _id)
  and duplicate ``mart_id`` rows are deduped deterministically.
- DDI joins ``monograph.object_id/precipitant_id -> item.item_id`` (NOT item._id),
  preferring generic ``brand_id IS NULL`` rows.
"""
from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from collections.abc import Callable, Iterator
from typing import Any

from app.rag import drug_html
from app.rag.drugs import EntityResolver, normalize_drug_name

EXCLUDED_GBX_TABLES = ("persons", "favorites", "history")

LXP_MAIN_VIEW = 22731
LXP_MAIN_CHAPTER = 2
LXP_LEGACY_CHAPTER = 1
NPD_VIEW = 22891
# Martindale labels span three views in this snapshot (26751 has 23 of the 38
# labels; 26752 and 26753 carry the remainder). All three are used.
MRD_VIEWS = (26751, 26752, 26753)


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_metadata(path: str) -> dict[str, Any]:
    stat = os.stat(path)
    return {
        "file": os.path.basename(path),
        "sha256": sha256_file(path),
        "size": stat.st_size,
        "mtime": stat.st_mtime,
    }


def open_readonly(path: str) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def lxp_version(conn: sqlite3.Connection) -> dict[str, Any]:
    row = conn.execute(
        "SELECT productcode, version_id, laststatement_id, build FROM version LIMIT 1"
    ).fetchone()
    if not row:
        return {}
    return {
        "productcode": row[0],
        "version_id": row[1],
        "laststatement_id": row[2],
        "build": row[3],
        "sourceVersion": f"lxp:{row[0]}:{row[1]}",
    }


def _rows(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
    conn.row_factory = sqlite3.Row
    return conn.execute(sql, params).fetchall()


# ---------------------------------------------------------------------------
# GBX: canonical entities + local products
# ---------------------------------------------------------------------------

def load_gbx(conn: sqlite3.Connection) -> dict[str, Any]:
    """Canonical ingredients and linked products (persons/favorites/history excluded)."""
    ingredients = _rows(
        conn,
        "SELECT _id, Name, Lexi_id, Lexi_GlobalId, Lexi_name, Mart_id, Mart_name FROM ActiveIngredient",
    )
    forms = {row["_id"]: row["Name"] for row in _rows(conn, "SELECT _id, Name FROM Form")}
    companies = {row["_id"]: row["Name"] for row in _rows(conn, "SELECT _id, Name FROM Company")}
    units = {
        row["_id"]: row["Name"]
        for row in _rows(conn, "SELECT _id, Name FROM Medicine_ActiveIngredient_Unit")
    }
    entities: list[dict[str, Any]] = []
    by_id: dict[int, dict[str, Any]] = {}
    used_ids: set[str] = set()
    used_normalized: set[str] = set()

    def _unique_drug_id(name: str, normalized: str, row_id: Any) -> str:
        """Collision-safe id: salt stripping can collapse distinct salts
        (calcium/sodium hydroxide -> hydroxide), so fall back to a full-name
        slug when the base id is degenerate or already taken."""
        base = f"drug:{normalized.replace(' ', '_')}" if len(normalized) >= 2 else ""
        if not base or base in used_ids:
            slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
            base = f"drug:{slug}" if slug else f"drug:ingredient_{row_id}"
        candidate = base
        counter = 2
        while candidate in used_ids:
            candidate = f"{base}_{counter}"
            counter += 1
        used_ids.add(candidate)
        return candidate

    for row in ingredients:
        name = str(row["Name"] or "").strip()
        normalized = normalize_drug_name(name)
        full_slug = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
        if not normalized or len(normalized) < 2:
            normalized = full_slug
        if not normalized:
            continue
        if normalized in used_normalized:
            # Same normalized name after salt stripping: keep a full-name key
            # so the unique normalizedName index never collides.
            normalized = full_slug or f"{normalized} {row['_id']}"
        if normalized in used_normalized:
            continue  # exact duplicate ingredient name in the snapshot
        used_normalized.add(normalized)
        entity: dict[str, Any] = {
            "drugId": _unique_drug_id(name, normalized, row["_id"]),
            "canonicalName": name,
            "normalizedName": normalized,
            "synonyms": sorted(
                {s for s in [str(row["Lexi_name"] or "").strip(), str(row["Mart_name"] or "").strip()] if s}
            ),
            "synonymsNormalized": [],
            "isCombination": False,
            "identifiers": {
                "gbxIngredientId": row["_id"],
                "lexiDocumentId": row["Lexi_id"],
                "lexiGlobalId": row["Lexi_GlobalId"],
                "martId": row["Mart_id"],
            },
            "source": "gbx2102.db/ActiveIngredient",
        }
        entity["synonymsNormalized"] = sorted(
            {normalize_drug_name(s) for s in entity["synonyms"] if normalize_drug_name(s)}
        )
        entities.append(entity)
        by_id[int(row["_id"])] = entity

    products: list[dict[str, Any]] = []
    links = _rows(
        conn,
        "SELECT Medicine_id, ActiveIngredient_id, Concentration, Unit_id FROM Medicine_ActiveIngredient",
    )
    by_medicine: dict[int, list[dict[str, Any]]] = {}
    for link in links:
        by_medicine.setdefault(int(link["Medicine_id"]), []).append(dict(link))
    medicines = _rows(
        conn,
        "SELECT _id, Name, Form_id, Company_id, Price, Size FROM Medicine",
    )
    for med in medicines:
        med_links = by_medicine.get(int(med["_id"])) or []
        if not med_links:
            continue  # only linked products (resolvable ingredient links) are imported
        ingredient_amounts = []
        canonical_ids = []
        for med_link in med_links:
            ingredient = by_id.get(int(med_link["ActiveIngredient_id"]))
            if not ingredient:
                continue
            canonical_ids.append(ingredient["drugId"])
            ingredient_amounts.append(
                {
                    "ingredient": ingredient["canonicalName"],
                    "drugId": ingredient["drugId"],
                    "amount": med_link["Concentration"],
                    "unit": units.get(med_link["Unit_id"], str(med_link["Unit_id"])),
                }
            )
        if not canonical_ids:
            continue
        raw_form = forms.get(med["Form_id"], "")
        products.append(
            {
                "productId": f"gbx:{med['_id']}",
                "name": str(med["Name"] or "").strip(),
                "canonicalDrugId": canonical_ids[0],
                "canonicalDrugIds": canonical_ids,
                "isCombination": len(canonical_ids) > 1,
                "ingredientAmounts": ingredient_amounts,
                "form": normalize_form(raw_form),
                "rawForm": raw_form,
                "packSize": med["Size"],
                "company": companies.get(med["Company_id"], ""),
                "price": med["Price"],
                "currency": "EGP",
                "market": "EG",
                "priceNote": "catalog snapshot, not a quote",
                "source": "gbx2102.db/Medicine",
            }
        )
    return {"entities": attach_entity_synonyms(entities, products), "products": products}


_BRAND_STOP = {
    "plus", "forte", "retard", "sr", "xr", "mr", "cr", "inj", "injection", "tab", "tabs",
    "tablet", "tablets", "cap", "caps", "capsule", "capsules", "syrup", "susp", "suspension",
    "solution", "sol", "eye", "ear", "oral", "nasal", "drops", "drop", "spray", "cream", "gel",
    "ointment", "lotion", "vial", "amp", "ampoule", "sachet", "powder", "adult", "child",
    "children", "junior", "baby", "extra", "max", "super", "mega", "novo", "pharma", "medical",
    "amoun", "life", "unitone", "mix", "pen", "kwikpen",
}


def _add_synonym(entity: dict[str, Any], value: str) -> None:
    value = str(value or "").strip()
    normalized = normalize_drug_name(value)
    if not value or not normalized:
        return
    canonical = str(entity.get("canonicalName") or "").strip().lower()
    if value.lower() == canonical or normalized == entity.get("normalizedName"):
        return
    existing = {str(s).strip().lower() for s in entity.get("synonyms") or []}
    if value.lower() not in existing:
        entity.setdefault("synonyms", []).append(value)
    normalized_set = set(entity.get("synonymsNormalized") or [])
    if normalized not in normalized_set:
        entity.setdefault("synonymsNormalized", []).append(normalized)
        entity["synonymsNormalized"] = sorted(set(entity["synonymsNormalized"]))


def attach_entity_synonyms(
    entities: list[dict[str, Any]], products: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Add brand / salt-part synonyms to canonical entities (deterministic).

    - canonical names with ' - ' / ' and ' parts contribute each part
      (``clavulanic acid - potassium clavulanate`` -> ``clavulanate``);
    - static Egypt/common brand map contributes brand names;
    - GBX product names contribute the leading brand phrase (``concor 5mg`` ->
      ``concor``) for the product's canonical ingredient(s).
    """
    from app.rag.drugs import STATIC_BRANDS

    by_id = {entity["drugId"]: entity for entity in entities}
    for entity in entities:
        name = str(entity.get("canonicalName") or "")
        parts = re.split(r"\s+-\s+|\s+and\s+|\s*/\s*", name)
        if len(parts) > 1:
            for part in parts:
                _add_synonym(entity, part)
    normalized_index = {
        str(entity.get("normalizedName") or ""): entity for entity in entities
    }
    for brand, generic in STATIC_BRANDS.items():
        brand_target = normalized_index.get(normalize_drug_name(generic))
        if brand_target is not None:
            _add_synonym(brand_target, brand)
    for product in products:
        words = re.split(r"\s+", str(product.get("name") or "").strip().lower())
        prefix: list[str] = []
        for word in words:
            if not word or any(ch.isdigit() for ch in word):
                break
            if not re.fullmatch(r"[a-z][a-z-]*", word):
                break
            if word in _BRAND_STOP:
                break
            prefix.append(word)
            if len(prefix) >= 3:
                break
        if not prefix:
            continue
        brand = prefix[0]
        phrase = " ".join(prefix)
        canonical_ids = list(product.get("canonicalDrugIds") or [])
        single = len(canonical_ids) == 1
        for drug_id in canonical_ids:
            target = by_id.get(drug_id)
            if target is None:
                continue
            # A single-ingredient product's brand belongs to that ingredient;
            # a combination product's brand (e.g. "concor amlo") must not make
            # the plain brand name ambiguous across its components.
            if single and len(brand) >= 4 and brand not in _BRAND_STOP:
                _add_synonym(target, brand)
            if len(prefix) > 1 and len(phrase) >= 5 and phrase not in _BRAND_STOP:
                _add_synonym(target, phrase)
    return entities


_FORM_MAP = {
    "tab": "tablet", "tabs": "tablet", "tablet": "tablet", "tablets": "tablet",
    "cap": "capsule", "caps": "capsule", "capsule": "capsule", "capsules": "capsule",
    "susp": "suspension", "suspension": "suspension", "syrup": "syrup",
    "vial": "vial", "amp": "ampoule", "ampoule": "ampoule", "amps": "ampoule",
    "inj": "injection", "injection": "injection", "cream": "cream", "oint": "ointment",
    "ointment": "ointment", "gel": "gel", "drops": "drops", "drop": "drops",
    "spray": "spray", "patch": "patch", "supp": "suppository", "suppository": "suppository",
    "sachet": "sachet", "eff": "effervescent", "inhaler": "inhaler", "sol": "solution",
    "solution": "solution", "lotion": "lotion", "foam": "foam", "powder": "powder",
}


def normalize_form(raw_form: str) -> str:
    text = str(raw_form or "").strip().lower()
    if not text:
        return "unspecified"
    for token in re.split(r"[\s/.-]+", text):
        if token in _FORM_MAP:
            return _FORM_MAP[token]
    return text


# ---------------------------------------------------------------------------
# Monographs (LXP / NPD / MRD)
# ---------------------------------------------------------------------------

def _sections(conn: sqlite3.Connection, field_table: str, label_sql: str) -> dict[int, list[dict[str, Any]]]:
    labels = {
        int(row["fieldtype_id"]): (str(row["label"]), int(row["sequence"] or 0))
        for row in _rows(conn, label_sql)
    }
    fields = _rows(conn, f"SELECT document_id, fieldtype_id, content FROM {field_table}")
    grouped: dict[int, list[dict[str, Any]]] = {}
    for field in fields:
        label = labels.get(int(field["fieldtype_id"]))
        if not label:
            continue
        content = str(field["content"] or "")
        if not content.strip():
            continue
        grouped.setdefault(int(field["document_id"]), []).append(
            {
                "label": label[0],
                "sectionLabel": label[0],
                "sequence": label[1],
                "fieldTypeId": int(field["fieldtype_id"]),
                "rawHtml": content,
            }
        )
    for sections in grouped.values():
        sections.sort(key=lambda item: item["sequence"])
    return grouped


def lxp_monographs(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    grouped = _sections(
        conn,
        "Lexi_Field",
        f"SELECT fieldtype_id, label, sequence FROM Lexi_Field_Label WHERE view_id = {LXP_MAIN_VIEW}",
    )
    docs = _rows(
        conn,
        "SELECT _id, globalid, chapter_id, title FROM Lexi_Document WHERE chapter_id IN (?, ?)",
        (LXP_MAIN_CHAPTER, LXP_LEGACY_CHAPTER),
    )
    seen_global: set[int] = set()
    monographs: list[dict[str, Any]] = []
    for doc in sorted(docs, key=lambda d: (0 if d["chapter_id"] == LXP_MAIN_CHAPTER else 1, d["_id"])):
        globalid = int(doc["globalid"] or 0)
        legacy = int(doc["chapter_id"]) != LXP_MAIN_CHAPTER
        if globalid and globalid in seen_global:
            continue  # chapter 2 wins; chapter 1 is legacy fallback only
        if legacy and globalid and any(
            m.get("globalId") == globalid for m in monographs
        ):
            continue
        if globalid:
            seen_global.add(globalid)
        monographs.append(
            {
                "source": "lexicomp",
                "sourceDocId": int(doc["_id"]),
                "globalId": globalid,
                "title": str(doc["title"] or "").strip(),
                "chapter": "Master Monographs" if legacy else "Lexi-Drugs",
                "legacy": legacy,
                "population": "adult",
                "sections": grouped.get(int(doc["_id"]), []),
            }
        )
    return monographs


def npd_monographs(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    grouped = _sections(
        conn,
        "pdh_field",
        f"SELECT fieldtype_id, label, sequence FROM pdh_viewfield WHERE view_id = {NPD_VIEW}",
    )
    docs = _rows(conn, "SELECT _id, globalid, title FROM pdh_document")
    return [
        {
            "source": "lexicomp_pediatric",
            "sourceDocId": int(doc["_id"]),
            "globalId": int(doc["globalid"] or 0),
            "title": str(doc["title"] or "").strip(),
            "population": "pediatric/neonatal",
            "legacy": False,
            "sections": grouped.get(int(doc["_id"]), []),
        }
        for doc in docs
    ]


def mrd_monographs(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    label_sql = (
        "SELECT fieldtype_id, label, sequence FROM mart_viewfield WHERE view_id IN "
        f"({','.join(str(v) for v in MRD_VIEWS)})"
    )
    grouped = _sections(conn, "mart_field", label_sql)
    docs = _rows(conn, "SELECT _id, mart_id, mart_name FROM mart_document_shortened ORDER BY _id")
    monographs: list[dict[str, Any]] = []
    seen_mart: set[int] = set()
    for doc in docs:
        mart_id = int(doc["mart_id"] or 0)
        if mart_id in seen_mart:
            continue  # 34 duplicate mart_id rows in this snapshot
        seen_mart.add(mart_id)
        monographs.append(
            {
                "source": "martindale",
                "sourceDocId": mart_id,
                "globalId": None,
                "title": str(doc["mart_name"] or "").strip(),
                "population": "international/off-label",
                "legacy": False,
                # join key is mart_id, never _id
                "sections": grouped.get(mart_id, []),
            }
        )
    return monographs


# ---------------------------------------------------------------------------
# DDI interactions
# ---------------------------------------------------------------------------

def ddi_interactions(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    items = _rows(conn, "SELECT _id, item_id, brand_id, name FROM item")
    by_item_id: dict[int, list[sqlite3.Row]] = {}
    for item in items:
        by_item_id.setdefault(int(item["item_id"]), []).append(item)
    # Label columns are named after their table in this snapshot.
    severity = {row["_id"]: row["severity"] for row in _rows(conn, "SELECT _id, severity FROM severity")}
    onset = {row["_id"]: row["onset"] for row in _rows(conn, "SELECT _id, onset FROM onset")}
    reliability = {row["_id"]: row["reliability"] for row in _rows(conn, "SELECT _id, reliability FROM reliability")}

    def generic_name(item_id: int) -> tuple[str, bool]:
        candidates = by_item_id.get(int(item_id)) or []
        if not candidates:
            return "", False
        generic = next((c for c in candidates if c["brand_id"] is None), None)
        chosen = generic or candidates[0]
        return str(chosen["name"] or "").strip(), generic is not None

    interactions: list[dict[str, Any]] = []
    for row in _rows(
        conn,
        "SELECT _id, risk, object_id, precipitant_id, summary, severity_id, onset_id, "
        "reliability_id, management FROM monograph",
    ):
        object_name, object_generic = generic_name(int(row["object_id"]))
        precipitant_name, precipitant_generic = generic_name(int(row["precipitant_id"]))
        interactions.append(
            {
                "interactionId": f"ddi:{row['object_id']}:{row['precipitant_id']}:{row['_id']}",
                "objectItemId": int(row["object_id"]),
                "precipitantItemId": int(row["precipitant_id"]),
                "objectName": object_name,
                "precipitantName": precipitant_name,
                "objectResolvedGeneric": object_generic,
                "precipitantResolvedGeneric": precipitant_generic,
                "severityRaw": row["severity_id"],
                "severityLabel": severity.get(row["severity_id"]),
                "riskRaw": row["risk"],
                "onsetRaw": row["onset_id"],
                "onsetLabel": onset.get(row["onset_id"]),
                "reliabilityRaw": row["reliability_id"],
                "reliabilityLabel": reliability.get(row["reliability_id"]),
                "summary": str(row["summary"] or ""),
                "management": str(row["management"] or ""),
                "source": "ddi2102.db/monograph",
            }
        )
    return interactions


def _table_has_label(conn: sqlite3.Connection, table: str) -> bool:
    try:
        cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]
    except Exception:
        return False
    return "label" in cols


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 5MCC disease plans + CLC calculator inventory
# ---------------------------------------------------------------------------

def cco_plans(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    labels = {int(r["fieldtype_id"]): str(r["label"]) for r in _rows(conn, "SELECT fieldtype_id, label FROM f5cc_fieldlabel")}
    fields = _rows(conn, "SELECT document_id, fieldtype_id, content FROM f5cc_field")
    names: dict[int, set[str]] = {}
    icd: dict[int, set[str]] = {}
    for row in _rows(
        conn,
        "SELECT idl.document_id, il.name, il._id FROM f5cc_indexitem_document idl "
        "LEFT JOIN f5cc_indexitem il ON il._id = idl.indexitem_id",
    ):
        doc_id = int(row["document_id"])
        text = str(row["name"] or "").strip()
        if not text:
            continue
        code = re.match(r"^([A-Z]\d{2}(?:\.\d+)?)\s*[-–]\s*(.+)$", text)
        if code:
            icd.setdefault(doc_id, set()).add(code.group(1))
            names.setdefault(doc_id, set()).add(code.group(2).strip())
        else:
            names.setdefault(doc_id, set()).add(text)
    plans: dict[int, dict[str, Any]] = {}
    for field in fields:
        doc_id = int(field["document_id"])
        label = labels.get(int(field["fieldtype_id"]), str(field["fieldtype_id"]))
        key = re.sub(r"[^a-z]", "", label.lower())
        plan = plans.setdefault(
            doc_id,
            {
                "conditionId": f"cco:{doc_id}",
                "name": "",
                "aliases": [],
                "icd10": [],
                "sections": {},
                "use": "plan-checklist-only",
                "source": "cco2102.db",
            },
        )
        cleaned = drug_html.clean_html(str(field["content"] or ""))
        if cleaned:
            plan["sections"][key] = cleaned
    for doc_id, plan in plans.items():
        all_names = sorted(names.get(doc_id) or [])
        plan["name"] = all_names[0] if all_names else f"Condition {doc_id}"
        plan["aliases"] = all_names[1:]
        plan["icd10"] = sorted(icd.get(doc_id) or [])
    return list(plans.values())


def clc_calculators(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    labels = {int(r["fieldtype_id"]): str(r["label"]) for r in _rows(conn, "SELECT fieldtype_id, label FROM clc_viewfield")}
    docs = {int(r["_id"]): str(r["title"] or "") for r in _rows(conn, "SELECT _id, title FROM clc_document")} if _has_column(conn, "clc_document", "title") else {}
    inventory: dict[int, dict[str, Any]] = {}
    for field in _rows(conn, "SELECT document_id, fieldtype_id, content FROM clc_field"):
        doc_id = int(field["document_id"])
        entry = inventory.setdefault(
            doc_id,
            {
                "calculatorId": f"clc:{doc_id}",
                "name": docs.get(doc_id, f"Calculator {doc_id}"),
                "labels": [],
                "executable": False,
                "note": "Metadata inventory only; embedded HTML/JS is never executed.",
                "source": "clc2102.db",
            },
        )
        label = labels.get(int(field["fieldtype_id"]))
        if label and label not in entry["labels"]:
            entry["labels"].append(label)
    return list(inventory.values())


def _has_column(conn: sqlite3.Connection, table: str, column: str) -> bool:
    try:
        return column in [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]
    except Exception:
        return False


# ---------------------------------------------------------------------------
# ID graph + section chunking
# ---------------------------------------------------------------------------

def build_id_graph(entities: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    lex: dict[str, str] = {}
    glob: dict[str, str] = {}
    mart: dict[str, str] = {}
    for entity in entities:
        identifiers = entity.get("identifiers") or {}
        if identifiers.get("lexiDocumentId"):
            lex[str(identifiers["lexiDocumentId"])] = entity["drugId"]
        if identifiers.get("lexiGlobalId"):
            glob[str(identifiers["lexiGlobalId"])] = entity["drugId"]
        if identifiers.get("martId"):
            mart[str(identifiers["martId"])] = entity["drugId"]
    return {"lexi": lex, "global": glob, "mart": mart}


def drug_id_for_monograph(
    monograph: dict[str, Any],
    graph: dict[str, dict[str, str]],
    resolver: EntityResolver,
) -> tuple[str, bool]:
    """Resolve a monograph to a canonical drug id via IDs first, then name."""
    source = monograph.get("source")
    if source == "lexicomp":
        hit = graph["lexi"].get(str(monograph.get("sourceDocId"))) or graph["global"].get(
            str(monograph.get("globalId"))
        )
        if hit:
            return hit, True
    if source == "lexicomp_pediatric":
        hit = graph["global"].get(str(monograph.get("globalId")))
        if hit:
            return hit, True
    if source == "martindale":
        hit = graph["mart"].get(str(monograph.get("sourceDocId")))
        if hit:
            return hit, True
    resolved = resolver.resolve(str(monograph.get("title") or ""))
    if resolved.get("status") == "resolved" and resolved.get("drugId"):
        return str(resolved["drugId"]), True
    fallback = normalize_drug_name(str(monograph.get("title") or "")) or f"unknown_{monograph.get('sourceDocId')}"
    return f"drug:{fallback.replace(' ', '_')}", False


EVIDENCE_CLASS_BY_SOURCE = {
    "lexicomp": "drug_label",
    "lexicomp_pediatric": "drug_label",
    "martindale": "drug_label_international",
    "5mcc": "checklist",
}


def monograph_section_chunks(
    monograph: dict[str, Any],
    drug_id: str,
    canonical_name: str,
    *,
    count_tokens: Callable[[str], int],
    max_tokens: int = 450,
    snapshot_date: str = "",
    keep_raw_html: bool = True,
) -> Iterator[dict[str, Any]]:
    """Yield exact-text retrieval chunks for every section of a monograph."""
    for section in monograph.get("sections") or []:
        cleaned = drug_html.clean_html(section.get("rawHtml") or "")
        if not cleaned:
            continue
        metadata = {
            "drugId": drug_id,
            "canonicalName": canonical_name,
            "source": monograph.get("source"),
            "sourceDocId": monograph.get("sourceDocId"),
            "sectionLabel": section.get("sectionLabel") or section.get("label"),
            "population": monograph.get("population"),
            "evidenceClass": EVIDENCE_CLASS_BY_SOURCE.get(str(monograph.get("source")), "drug_label"),
            "reviewStatus": "unreviewed",
            "snapshotDate": snapshot_date,
            "legacy": bool(monograph.get("legacy")),
        }
        if keep_raw_html:
            metadata["rawHtml"] = section.get("rawHtml") or ""
        yield from drug_html.build_section_chunks(
            cleaned,
            metadata=metadata,
            max_tokens=max_tokens,
            count_tokens=count_tokens,
        )


# ---------------------------------------------------------------------------
# Curated-seed dose rules (assisted deterministic extraction, UNREVIEWED)
# ---------------------------------------------------------------------------

# Initial formulary seed (~80 common acute/ICU/ED drugs). Every emitted rule is
# review.status="unreviewed"; DRUG_RULE_REVIEW_REQUIRED keeps them reference-only.
DOSE_RULE_FORMULARY: frozenset[str] = frozenset(
    {
        "ceftriaxone", "cefepime", "cefazolin", "cefuroxime", "ceftazidime",
        "piperacillin-tazobactam", "meropenem", "imipenem", "ertapenem",
        "vancomycin", "linezolid", "clindamycin", "metronidazole", "azithromycin",
        "clarithromycin", "levofloxacin", "ciprofloxacin", "moxifloxacin",
        "amoxicillin", "amoxicillin-clavulanate", "ampicillin", "benzylpenicillin",
        "gentamicin", "amikacin", "tobramycin", "doxycycline",
        "trimethoprim-sulfamethoxazole", "warfarin", "apixaban", "rivaroxaban",
        "enoxaparin", "heparin", "aspirin", "clopidogrel", "ticagrelor",
        "atorvastatin", "simvastatin", "metoprolol", "bisoprolol", "carvedilol",
        "lisinopril", "enalapril", "ramipril", "valsartan", "losartan",
        "amlodipine", "furosemide", "spironolactone", "hydrochlorothiazide",
        "norepinephrine", "epinephrine", "vasopressin", "hydrocortisone",
        "methylprednisolone", "prednisone", "omeprazole", "pantoprazole",
        "ondansetron", "paracetamol", "acetaminophen", "ibuprofen", "diclofenac",
        "digoxin", "amiodarone", "fluconazole", "ketoconazole", "allopurinol",
        "colchicine", "phenytoin", "valproate", "levothyroxine", "metformin",
        "gliclazide", "sitagliptin", "salbutamol", "morphine", "fentanyl",
        "midazolam", "propofol", "haloperidol", "insulin human", "regular insulin",
    }
)

_DOSE_RULE_LABELS = ("Dosing: Adult", "Dosing: Pediatric", "Dosing: Neonatal")
_POP_BY_LABEL = {
    "Dosing: Adult": "adult",
    "Dosing: Pediatric": "pediatric",
    "Dosing: Neonatal": "neonatal",
}
_ROUTE_PATTERNS = (
    (re.compile(r"\b(?:intravenous|i\.?v\.?)\b", re.I), "intravenous"),
    (re.compile(r"\b(?:intramuscular|i\.?m\.?)\b", re.I), "intramuscular"),
    (re.compile(r"\b(?:subcutaneous|subcut(?:aneous)?|s\.?c\.?)\b", re.I), "subcutaneous"),
    (re.compile(r"\b(?:oral(?:ly)?|p\.?o\.?|by mouth)\b", re.I), "oral"),
    (re.compile(r"\b(?:inhaled|inhalation|nebulized)\b", re.I), "inhaled"),
    (re.compile(r"\b(?:topical|transdermal)\b", re.I), "topical"),
    (re.compile(r"\b(?:rectal|p\.?r\.?)\b", re.I), "rectal"),
    (re.compile(r"\bophthalmic\b", re.I), "ophthalmic"),
)
_DOSE_RE = re.compile(
    r"(\d+(?:\.\d+)?(?:\s*(?:-|to)\s*\d+(?:\.\d+)?)?)\s*(mg|mcg|µg|g|units?|iu|meq|mmol|ml)"
    r"(?:\s*/\s*(kg|m2|day|d|dose))?",
    re.I,
)
_FREQ_RE = re.compile(
    r"(?:every\s+\d+(?:\s*(?:-|to)\s*\d+)?\s*(?:hours?|hrs?|h)\b|"
    r"once\s+(?:daily|a\s+day)|twice\s+daily|three\s+times\s+daily|four\s+times\s+daily|"
    r"(?:once|twice|three\s+times|four\s+times)\s+(?:daily|a\s+day|per\s+day)|"
    r"daily|every\s+other\s+day|q\d+\s*h\b|q\.?d\.?|b\.?i\.?d\.?|t\.?i\.?d\.?|q\.?i\.?d\.?)",
    re.I,
)
_DURATION_RE = re.compile(
    r"\bfor\s+(?:\d+(?:\.\d+)?(?:\s*(?:-|to)\s*\d+(?:\.\d+)?)?)\s*(?:days?|weeks?|months?)\b",
    re.I,
)
_MAX_DOSE_RE = re.compile(
    r"\bmax(?:imum)?(?:\s+(?:daily\s+|single\s+)?dose)?\s*[:=]?\s*"
    r"(\d+(?:\.\d+)?(?:\s*(?:-|to)\s*\d+(?:\.\d+)?)?)\s*(mg|mcg|g|units?)(?:\s*/\s*(?:day|dose))?",
    re.I,
)
_RENAL_BAND_RE = re.compile(
    r"(?:crcl|gfr|creatinine\s+clearance)\s*(?:of\s*)?(?:>=|≥|>)?\s*"
    r"(\d+)(?:\s*(?:-|to)\s*(\d+))?\s*(ml/min(?:/1\.73\s*m2)?)",
    re.I,
)


def _normalize_formulary_name(name: str) -> str:
    text = str(name or "").lower().strip()
    text = re.sub(r"\band\b", "-", text)
    text = re.sub(r"\s*/\s*", "-", text)
    text = re.sub(r"\s*-\s*", "-", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" -")


def in_formulary(name: str | None) -> bool:
    """Exact normalized match against the curated seed formulary (no combos/substrings)."""
    normalized = _normalize_formulary_name(name or "")
    if not normalized:
        return False
    return normalized in DOSE_RULE_FORMULARY


def ddi_generic_names(conn: sqlite3.Connection) -> list[str]:
    """Generic DDI item names (brand_id IS NULL) that can name a drug id."""
    rows = _rows(
        conn,
        "SELECT DISTINCT name FROM item WHERE brand_id IS NULL "
        "AND TRIM(COALESCE(name, '')) <> '' ORDER BY name",
    )
    return sorted({str(row["name"]).strip() for row in rows if str(row["name"] or "").strip()})


def ddi_extra_entities(names: list[str], resolver: EntityResolver) -> list[dict[str, Any]]:
    """Canonical entities for DDI generic names absent from the GBX catalog.

    Keeps DDI resolution broad (Lexi-Drugs covers far more drugs than the
    Egypt-market catalog) with the same ``drug:<normalized>`` id scheme that
    unresolved monographs already use.
    """
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for name in names:
        normalized = normalize_drug_name(name)
        if not normalized or len(normalized) < 2 or normalized in seen:
            continue
        if resolver.has_exact(name):
            continue
        slug = normalized.replace(" ", "_")
        drug_id = f"drug:{slug}"
        suffix = 2
        while any(item["drugId"] == drug_id for item in out):
            drug_id = f"drug:{slug}_{suffix}"
            suffix += 1
        seen.add(normalized)
        out.append(
            {
                "drugId": drug_id,
                "canonicalName": name,
                "normalizedName": normalized,
                "synonyms": [name],
                "synonymsNormalized": [normalized],
                "isCombination": False,
                "identifiers": {},
                "source": "ddi2102.db/item",
            }
        )
    return out


def _route_of(text: str) -> str | None:
    for pattern, route in _ROUTE_PATTERNS:
        if pattern.search(text):
            return route
    return None


def _weight_basis(text: str) -> str:
    lowered = text.lower()
    if "adjusted body weight" in lowered or "adjbw" in lowered or "adj bw" in lowered:
        return "adjusted"
    if "ideal body weight" in lowered or "ibw" in lowered:
        return "ideal"
    if "actual body weight" in lowered or "abw" in lowered:
        return "actual"
    return "unspecified"


def _renal_bands(text: str) -> list[dict[str, Any]]:
    bands: list[dict[str, Any]] = []
    for match in _RENAL_BAND_RE.finditer(text):
        unit_raw = match.group(3).lower().replace(" ", "")
        gfr_unit = "mL/min/1.73 m²" if "1.73" in unit_raw else "mL/min"
        tail = text[match.end() : match.end() + 140]
        tail = re.split(r"(?<=[.;])\s|\n", tail.strip())[0].strip(" :;-")
        bands.append(
            {
                "minGfr": int(match.group(1)),
                "maxGfr": int(match.group(2)) if match.group(2) else None,
                "gfrUnit": gfr_unit,
                "dose": tail or None,
            }
        )
    return bands


def _numeric_tokens(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text or ""))


def extract_dose_rules(
    monograph: dict[str, Any],
    drug_id: str,
    canonical_name: str,
    *,
    formulary: frozenset[str] = DOSE_RULE_FORMULARY,
    max_rules: int = 25,
) -> list[dict[str, Any]]:
    """Deterministic candidate dose rules from Dosing sections (all UNREVIEWED).

    Every numeric token in dose/frequency/duration/maxDose/renalBands must
    appear verbatim in ``source.quote`` (plain numeric check + units.number_issues).
    Blocks failing validation are dropped, never repaired.
    """
    from app.rag import units as unit_lib

    if not in_formulary(canonical_name) and _normalize_formulary_name(canonical_name) not in formulary:
        return []
    source = str(monograph.get("source") or "")
    prefix = {"lexicomp": "lxp", "lexicomp_pediatric": "npd"}.get(source, source or "drug")
    rules: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for section in monograph.get("sections") or []:
        label = str(section.get("sectionLabel") or section.get("label") or "")
        if label not in _DOSE_RULE_LABELS:
            continue
        cleaned = drug_html.clean_html(section.get("rawHtml") or "")
        if not cleaned:
            continue
        age_group = _POP_BY_LABEL.get(label, "adult")
        blocks = [b.strip() for b in re.split(r"\n\s*\n", cleaned) if b.strip()]
        section_index = 0
        for block in blocks:
            if len(block) > 1500:
                # Oversized block: fall back to sentence-sized pieces.
                pieces = re.split(r"(?<=[.;])\s+(?=[A-Z0-9])", block)
            else:
                pieces = [block]
            for piece in pieces:
                if section_index >= max_rules:
                    break
                flat = re.sub(r"\s+", " ", piece).strip()
                if not flat or len(flat) < 8:
                    continue
                if re.search(
                    r"senior editor|editor[- ]in[- ]chief|pharmd|best available evidence",
                    flat,
                    re.I,
                ):
                    continue  # editorial/attribution preamble, not a dosing instruction
                dose_match = None
                for candidate_match in _DOSE_RE.finditer(flat):
                    tail_after = flat[candidate_match.end() : candidate_match.end() + 5].lower()
                    if tail_after.startswith("/min") or tail_after.startswith(" /min"):
                        continue  # renal threshold (mL/min), not a dose
                    before = flat[max(0, candidate_match.start() - 14) : candidate_match.start()].lower()
                    if re.search(r"(?:crcl|gfr|clearance)\s*(?:of\s*)?(?:>=|≥|>)?\s*$", before):
                        continue
                    dose_match = candidate_match
                    break
                if not dose_match:
                    continue
                quote = flat[:700]
                dose_text = dose_match.group(0).strip()
                per_kg = bool(dose_match.group(3) and dose_match.group(3).lower() == "kg") or bool(
                    re.search(r"per\s+kg|/\s*kg\b", flat, re.I)
                )
                unit = dose_match.group(2).lower()
                amount_raw = re.sub(r"\s+", "", dose_match.group(1))
                amount_parts = re.split(r"(?:-|to)", amount_raw, flags=re.I)
                try:
                    amount = float(amount_parts[0])
                except ValueError:
                    continue
                prefix_text = flat[: dose_match.start()].strip(" :-–—")
                indication = None
                if prefix_text:
                    candidate = prefix_text.split(":")[-1].strip(" :-–—") if ":" in prefix_text else prefix_text
                    candidate = re.sub(r"^(?:[-•*#]+\s*)", "", candidate).strip()
                    names_to_drop = {
                        canonical_name.strip().lower(),
                        str(monograph.get("title") or "").strip().lower(),
                    }
                    if (
                        2 <= len(candidate) <= 160
                        and candidate.lower() not in names_to_drop
                        and not re.fullmatch(
                            r"(?:oral|po|by mouth|iv|intravenous|im|intramuscular|sc|subcutaneous|"
                            r"topical|inhaled|rectal|nebulized|parenteral)",
                            candidate.strip().lower(),
                        )
                        and not re.search(r"\b(?:dose|dosing|usual|usual adult)\b\s*$", candidate, re.I)
                    ):
                        indication = candidate
                freq_match = _FREQ_RE.search(flat[dose_match.end() :] if dose_match.end() < len(flat) else "")
                frequency = freq_match.group(0).strip() if freq_match else None
                dur_match = _DURATION_RE.search(flat)
                duration = dur_match.group(0).strip() if dur_match else None
                max_match = _MAX_DOSE_RE.search(flat)
                max_dose = (
                    {"amount": max_match.group(1).strip(), "unit": max_match.group(2).lower()}
                    if max_match
                    else None
                )
                route = _route_of(flat)
                bands = _renal_bands(flat)
                if not frequency and not route and not bands:
                    continue  # no dosing context (e.g. a bare max-dose or monitoring line)
                # Numeric provenance: every extracted number must be in the quote.
                extracted_numbers = _numeric_tokens(dose_text) | _numeric_tokens(frequency or "") | _numeric_tokens(duration or "")
                if max_dose:
                    extracted_numbers |= _numeric_tokens(str(max_dose.get("amount") or ""))
                for band in bands:
                    extracted_numbers |= _numeric_tokens(str(band.get("dose") or ""))
                if not extracted_numbers <= _numeric_tokens(quote):
                    continue
                unit_issues = unit_lib.number_issues(dose_text, quote)
                if unit_issues:
                    continue
                dedupe_key = (indication or "", dose_text.lower(), route or "", (frequency or "").lower())
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
                rules.append(
                    {
                        "ruleId": f"{prefix}:{monograph.get('sourceDocId')}:{slug}:{section_index}",
                        "drugId": drug_id,
                        "canonicalName": canonical_name,
                        "indication": indication,
                        "population": {
                            "ageGroup": age_group,
                            "minAge": 18 if age_group == "adult" else None,
                            "weightBased": per_kg,
                            "weightBasis": _weight_basis(flat) if per_kg else None,
                        },
                        "route": route,
                        "formulation": None,
                        "dose": {
                            "amount": amount,
                            "amountText": dose_match.group(1).strip(),
                            "unit": unit,
                            "perKg": per_kg,
                            "text": dose_text,
                        },
                        "frequency": frequency,
                        "duration": duration,
                        "maxDose": max_dose,
                        "renalBands": bands,
                        "hepatic": None,
                        "source": {
                            "source": source,
                            "sourceDocId": monograph.get("sourceDocId"),
                            "fieldLabel": label,
                            "quote": quote,
                        },
                        "extraction": {
                            "method": "deterministic-seed-parser",
                            "confidence": "medium" if indication else "low",
                        },
                        "validation": {
                            "numericTokensInQuote": True,
                            "unitIssues": [],
                        },
                        "review": {"status": "unreviewed", "reviewer": None, "reviewedAt": None},
                    }
                )
                section_index += 1
    return rules
