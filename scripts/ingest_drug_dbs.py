"""Ingest the 7 decrypted drug SQLite snapshots into the SEPARATE clinical_drugs DB.

Usage (from the repository root, API venv activated):

    python scripts/ingest_drug_dbs.py --i-confirm-local-license
    python scripts/ingest_drug_dbs.py --i-confirm-local-license --only-drugs amoxicillin warfarin
    python scripts/ingest_drug_dbs.py --i-confirm-local-license --index-embeddings

The source files are opened read-only (``mode=ro``) and are never modified.
Nothing is written to ``clinical_rag`` (guideline chunks/indexes stay untouched).
Lexicomp/Martindale/5MCC are proprietary: the license confirmation flag is
mandatory, and no content is sent to an external LLM by this script.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import os
import sys
from pathlib import Path

import pymongo

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "services" / "api"))

from app.core.config import get_settings  # noqa: E402
from app.rag import drug_etl, drug_html, embed_tokens  # noqa: E402
from app.rag.drugs import EntityResolver  # noqa: E402

FILES = {
    "gbx": "gbx2102.db",
    "lxp": "lxp2102.db",
    "npd": "npd2102.db",
    "mrd": "mrd2102.db",
    "ddi": "ddi2102.db",
    "cco": "cco2102.db",
    "clc": "clc2102.db",
}


def _batch(collection, docs, batch_size=500):
    for start in range(0, len(docs), batch_size):
        chunk = docs[start : start + batch_size]
        if chunk:
            collection.insert_many(chunk, ordered=False)


def _replace(collection, key: str, value, docs, batch_size=500):
    collection.delete_many({key: value})
    _batch(collection, docs, batch_size=batch_size)
    return len(docs)


def _embed_chunks(db, settings, only_ids=None):
    """Optional: embed drug_section_chunks via the LOCAL inference server."""
    import httpx

    query = {"embedding": {"$exists": False}}
    if only_ids:
        query["drugId"] = {"$in": list(only_ids)}
    cursor = db.drug_section_chunks.find(query, {"text": 1, "canonicalName": 1, "sectionLabel": 1})
    token = settings.colab_token
    base = settings.colab_base_url.rstrip("/")
    headers = {"X-Inference-Token": token}
    batch, ids = [], []
    total = 0
    with httpx.Client(timeout=120.0) as client:
        for doc in cursor:
            text = (doc.get("text") or "")[:4000]
            if not text:
                continue
            batch.append(text)
            ids.append(doc["_id"])
            if len(batch) >= 32:
                total += _send_embed(client, base, headers, db, batch, ids, settings)
                batch, ids = [], []
        if batch:
            total += _send_embed(client, base, headers, db, batch, ids, settings)
    return total


def _send_embed(client, base, headers, db, batch, ids, settings):
    response = client.post(
        f"{base}/embed",
        json={"texts": batch, "mode": "document", "embedder_id": settings.embedding_profile},
        headers=headers,
    )
    response.raise_for_status()
    vectors = response.json().get("embeddings") or response.json().get("vectors") or []
    for doc_id, vector in zip(ids, vectors, strict=False):
        db.drug_section_chunks.update_one(
            {"_id": doc_id},
            {"$set": {"embedding": vector, "embeddingDim": len(vector),
                      "embeddingProfile": settings.embedding_profile}},
        )
    return len(vectors)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--i-confirm-local-license", action="store_true", required=True,
                        help="Confirm you hold a local license for Lexicomp/Martindale/5MCC/CLC content.")
    parser.add_argument("--path", default=None, help="Override DRUG_KB_PATH.")
    parser.add_argument("--db", default=None, help="Override DRUG_DB_NAME (default clinical_drugs).")
    parser.add_argument("--mongo-uri", default=None, help="Override MONGODB_URI.")
    parser.add_argument("--only-drugs", nargs="*", default=None,
                        help="Limit monograph/section import to these drug names (fast dev subsets).")
    parser.add_argument("--index-embeddings", action="store_true",
                        help="Embed drug_section_chunks with the local inference server afterwards.")
    parser.add_argument("--max-tokens", type=int, default=450)
    parser.add_argument("--skip-dose-rules", action="store_true",
                        help="Skip the curated-seed drug_dose_rules extraction (Dosing: Adult/Pediatric/Neonatal).")
    parser.add_argument("--skip", nargs="*", default=[], choices=list(FILES),
                        help="Skip selected sources.")
    parser.add_argument("--embed-only", action="store_true",
                        help="Only embed drug_section_chunks (respecting --only-drugs) and ensure drug indexes; no SQLite reads.")
    args = parser.parse_args()

    settings = get_settings()
    base = Path(args.path or settings.drug_kb_path)
    db_name = args.db or settings.drug_db_name
    if db_name == settings.mongodb_db:
        raise SystemExit("Refusing to ingest into the guideline database; use a separate DRUG_DB_NAME.")
    snapshot_date = dt.date.today().isoformat()
    only = {name.strip().lower() for name in args.only_drugs} if args.only_drugs else None

    manifest = {"_id": "manifest", "ingestedAt": dt.datetime.now(dt.UTC).isoformat(),
                "snapshotDate": snapshot_date, "files": {}, "counts": {}, "onlyDrugs": sorted(only) if only else None}

    client = pymongo.MongoClient(args.mongo_uri or settings.mongodb_uri)
    db = client[db_name]
    if args.embed_only:
        only_ids = None
        if only:
            only_ids = [
                e["drugId"] for e in db.drug_entities.find({}, {"drugId": 1, "canonicalName": 1})
                if any(t in str(e.get("canonicalName") or "").lower() for t in only)
            ] or ["__none__"]
        embedded = _embed_chunks(db, settings, only_ids=only_ids)
        print(f"Embedded {embedded} drug_section_chunks via {settings.colab_base_url}", flush=True)
        from app.db.indexes import ensure_all_drug_indexes
        from app.db.mongo import get_client as async_client

        async def _indexes_only():
            await ensure_all_drug_indexes(async_client()[db_name])

        asyncio.run(_indexes_only())
        print("Drug indexes ensured (drug_sections_vector / drug_sections_search).", flush=True)
        client.close()
        return
    count_tokens = embed_tokens.get_token_counter(settings.embedding_model).count

    gbx = {"entities": [], "products": []}
    if "gbx" not in args.skip:
        path = base / FILES["gbx"]
        manifest["files"]["gbx"] = drug_etl.snapshot_metadata(str(path))
        with drug_etl.open_readonly(str(path)) as conn:
            gbx = drug_etl.load_gbx(conn)
        for product in gbx["products"]:
            product["snapshotDate"] = snapshot_date
        manifest["counts"]["drug_entities"] = _replace(db.drug_entities, "source", "gbx2102.db/ActiveIngredient", gbx["entities"])
        manifest["counts"]["drug_products"] = _replace(db.drug_products, "source", "gbx2102.db/Medicine", gbx["products"])
        print(f"GBX: {len(gbx['entities'])} entities, {len(gbx['products'])} products (persons/favorites/history excluded)")

    resolver = EntityResolver(gbx["entities"]) if gbx["entities"] else EntityResolver.static_fallback()
    graph = drug_etl.build_id_graph(gbx["entities"])
    canonical_names = {e["drugId"]: e["canonicalName"] for e in gbx["entities"]}
    dose_rules: list[dict] = []

    for key in ("lxp", "npd", "mrd"):
        if key in args.skip:
            continue
        path = base / FILES[key]
        manifest["files"][key] = drug_etl.snapshot_metadata(str(path))
        with drug_etl.open_readonly(str(path)) as conn:
            if key == "lxp":
                manifest["lxpVersion"] = drug_etl.lxp_version(conn)
                monographs = drug_etl.lxp_monographs(conn)
            elif key == "npd":
                monographs = drug_etl.npd_monographs(conn)
            else:
                monographs = drug_etl.mrd_monographs(conn)
        kept, chunks, unresolved = [], [], 0
        for mono in monographs:
            drug_id, resolved = drug_etl.drug_id_for_monograph(mono, graph, resolver)
            name = canonical_names.get(drug_id) or mono.get("title") or drug_id
            if only and not any(token in str(name).lower() or token in str(mono.get("title", "")).lower() for token in only):
                continue
            unresolved += 0 if resolved else 1
            mono["drugId"] = drug_id
            mono["canonicalName"] = name
            mono["snapshotDate"] = snapshot_date
            kept.append(mono)
            chunks.extend(drug_etl.monograph_section_chunks(
                mono, drug_id, name, count_tokens=count_tokens,
                max_tokens=args.max_tokens, snapshot_date=snapshot_date, keep_raw_html=False,
            ))
        source = {"lxp": "lexicomp", "npd": "lexicomp_pediatric", "mrd": "martindale"}[key]
        db.drug_monographs.delete_many({"source": source})
        for mono in kept:
            doc = dict(mono)
            sections = doc.get("sections") or []
            for section in sections:
                section["text"] = drug_html.clean_html(section.get("rawHtml") or "")
            _batch(db.drug_monographs, [doc])
        db.drug_section_chunks.delete_many({"source": source})
        _batch(db.drug_section_chunks, chunks)
        manifest["counts"][f"monographs_{source}"] = len(kept)
        manifest["counts"][f"section_chunks_{source}"] = len(chunks)
        if key in ("lxp", "npd") and not args.skip_dose_rules:
            for mono in kept:
                name = mono.get("canonicalName") or mono.get("title") or ""
                if not drug_etl.in_formulary(name):
                    continue
                extracted = drug_etl.extract_dose_rules(mono, mono["drugId"], name)
                for rule in extracted:
                    rule["snapshotDate"] = snapshot_date
                dose_rules.extend(extracted)
        print(f"{key.upper()}: {len(kept)} monographs, {len(chunks)} section chunks, {unresolved} name-fallback ids")

    if not args.skip_dose_rules and dose_rules:
        # Curated-seed extraction: every row is UNREVIEWED and reference-only.
        db.drug_dose_rules.delete_many({"extraction.method": "deterministic-seed-parser"})
        _batch(db.drug_dose_rules, dose_rules)
        manifest["counts"]["drug_dose_rules"] = len(dose_rules)
        print(f"DOSING: {len(dose_rules)} unreviewed seed dose rules (numeric provenance checked)")
    elif not args.skip_dose_rules:
        print("DOSING: no seed dose rules extracted")

    if "ddi" not in args.skip:
        path = base / FILES["ddi"]
        manifest["files"]["ddi"] = drug_etl.snapshot_metadata(str(path))
        with drug_etl.open_readonly(str(path)) as conn:
            interactions = drug_etl.ddi_interactions(conn)
            generic_names = drug_etl.ddi_generic_names(conn)
        extra_entities = drug_etl.ddi_extra_entities(generic_names, resolver)
        if extra_entities:
            db.drug_entities.insert_many(extra_entities, ordered=False)
            manifest["counts"]["drug_entities"] = manifest["counts"].get("drug_entities", 0) + len(extra_entities)
            resolver = EntityResolver([*gbx["entities"], *extra_entities])
            print(f"DDI: +{len(extra_entities)} lexicon-only drug entities for DDI generic names", flush=True)
        for record in interactions:
            obj = resolver.resolve(record["objectName"])
            pre = resolver.resolve(record["precipitantName"])
            record["objectDrugId"] = obj.get("drugId") or f"unresolved:{record['objectItemId']}"
            record["precipitantDrugId"] = pre.get("drugId") or f"unresolved:{record['precipitantItemId']}"
            record["resolved"] = bool(obj.get("drugId") and pre.get("drugId"))
            record["pairKey"] = "|".join(sorted([record["objectDrugId"], record["precipitantDrugId"]]))
            record["snapshotDate"] = snapshot_date
        manifest["counts"]["drug_interactions"] = _replace(db.drug_interactions, "source", "ddi2102.db/monograph", interactions)
        resolved_pairs = sum(1 for r in interactions if r["resolved"])
        print(f"DDI: {len(interactions)} monographs, {resolved_pairs} fully resolved pairs")

    if "cco" not in args.skip:
        path = base / FILES["cco"]
        manifest["files"]["cco"] = drug_etl.snapshot_metadata(str(path))
        with drug_etl.open_readonly(str(path)) as conn:
            plans = drug_etl.cco_plans(conn)
        for plan in plans:
            plan["snapshotDate"] = snapshot_date
            plan["evidenceClass"] = "checklist"
        manifest["counts"]["disease_plans"] = _replace(db.disease_plans, "source", "cco2102.db", plans)
        print(f"5MCC: {len(plans)} condition plans (plan-checklist-only)")

    if "clc" not in args.skip:
        path = base / FILES["clc"]
        manifest["files"]["clc"] = drug_etl.snapshot_metadata(str(path))
        with drug_etl.open_readonly(str(path)) as conn:
            calculators = drug_etl.clc_calculators(conn)
        manifest["counts"]["drug_calculators_meta"] = _replace(db.drug_calculators_meta, "source", "clc2102.db", calculators)
        print(f"CLC: {len(calculators)} calculator metadata rows (no JS executed)")

    db.drug_ingest_manifest.replace_one({"_id": "manifest"}, manifest, upsert=True)

    if args.index_embeddings and settings.drug_index_embeddings:
        only_ids = None
        if only:
            only_ids = [e["drugId"] for e in gbx["entities"] if any(t in e["canonicalName"].lower() for t in only)] or None
        embedded = _embed_chunks(db, settings, only_ids=only_ids)
        print(f"Embedded {embedded} drug_section_chunks via {settings.colab_base_url}")
        from app.db.indexes import ensure_all_drug_indexes
        from app.db.mongo import get_client as async_client

        async def _indexes():
            await ensure_all_drug_indexes(async_client()[db_name])

        asyncio.run(_indexes())
        print("Drug indexes ensured (drug_sections_vector / drug_sections_search).")
    else:
        print("Next: python -m app.bootstrap.drug_indexes  (from services/api)")

    print(f"Manifest written to {db_name}.drug_ingest_manifest. clinical_rag was not modified.")
    client.close()


if __name__ == "__main__":
    main()
