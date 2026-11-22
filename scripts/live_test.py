"""Repeatable live end-to-end test for the Clinical RAG Platform.

It exercises:
  register/login -> workspace -> PDF upload -> parse/chunk -> chunk review
  -> embedding/index -> vector retrieval -> draft/verify -> run persistence.

It does not require a real LLM if COLAB_BASE_URL points at a contract-compatible
stub, but it is also the right script to run against the real Colab models.

Example:
    python scripts/live_test.py
    python scripts/live_test.py --full-case
    python scripts/live_test.py --base-url http://localhost:8000/api/v1 \
        --email demo@clinicalrag.app --password DemoPass123!
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import httpx
import pymupdf

DEFAULT_CASE = (
    "An 86-year-old woman is admitted with hypotension (BP 80/50), fever 38.5 C, "
    "dyspnea and cough. SpO2 85% on room air, HR 110, RR 30. CT chest shows right "
    "lower lobe consolidation. Home medications include bisoprolol, valsartan, "
    "aspirin and clopidogrel. Labs: Hb 9.5 g/dL, WBC 22,000/uL, platelets 25,000/uL, "
    "creatinine 2.5 mg/dL, potassium 3.0 mmol/L, magnesium 1.6 mg/dL, albumin 2.5 g/dL."
)


def make_pdf(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(
        pymupdf.Rect(72, 72, 520, 700),
        "Septic Shock\n\n"
        "In adults with septic shock, we recommend norepinephrine as the first-line "
        "vasopressor over dopamine. We recommend a target mean arterial pressure of "
        "65 mmHg. Fluid resuscitation with crystalloid should be started immediately.\n",
        fontsize=12,
    )
    page = doc.new_page()
    page.insert_textbox(
        pymupdf.Rect(72, 72, 520, 700),
        "Antimicrobial Therapy\n\n"
        "We recommend starting empirical antibiotics within one hour in septic shock. "
        "Blood cultures should be obtained before antibiotics when this does not delay "
        "treatment. Antimicrobial therapy should be reassessed daily for de-escalation.\n",
        fontsize=12,
    )
    doc.save(path)
    doc.close()


class LiveTest:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.client = httpx.Client(base_url=args.base_url, timeout=60)
        self.workspace_id: str | None = None
        self.document_id: str | None = None

    def fail(self, label: str, response: httpx.Response) -> None:
        print(f"FAIL {label}: HTTP {response.status_code} — {response.text[:800]}")
        raise SystemExit(1)

    def ok(self, label: str, response: httpx.Response) -> dict:
        if response.status_code >= 400:
            self.fail(label, response)
        print(f"OK   {label}")
        try:
            return response.json()
        except ValueError:
            return {}

    def login(self) -> None:
        response = self.client.post(
            "/auth/register",
            json={
                "email": self.args.email,
                "password": self.args.password,
                "displayName": "Live Test User",
            },
        )
        if response.status_code == 409:
            response = self.client.post(
                "/auth/login",
                json={"email": self.args.email, "password": self.args.password},
            )
        if response.status_code >= 400:
            self.fail("register/login", response)
        data = response.json()
        self.client.headers["Authorization"] = f"Bearer {data['accessToken']}"
        print(f"OK   authenticated {self.args.email}")

    def workspace(self) -> None:
        workspaces = self.ok("list workspaces", self.client.get("/workspaces"))
        workspace = next(
            (w for w in workspaces if w["name"] == self.args.workspace), None
        )
        if not workspace:
            workspace = self.ok(
                "create workspace",
                self.client.post("/workspaces", json={"name": self.args.workspace}),
            )
        self.workspace_id = workspace["id"]
        print(f"     workspace={self.workspace_id}")

    def wait_document(self, expected: set[str], timeout: float = 180) -> dict:
        assert self.workspace_id
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            response = self.client.get(
                f"/workspaces/{self.workspace_id}/documents/{self.document_id}"
            )
            if response.status_code >= 400:
                self.fail("get document", response)
            data = response.json()
            last = data.get("status")
            if last in expected:
                return data
            if last == "failed":
                print("Document processing failed; inspect the worker logs.")
                raise SystemExit(1)
            time.sleep(1.5)
        raise SystemExit(f"Timed out waiting for document; last status={last}")

    def wait_run(self, run_id: str, timeout: float = 300) -> dict:
        assert self.workspace_id
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            response = self.client.get(
                f"/workspaces/{self.workspace_id}/analyze/{run_id}"
            )
            if response.status_code >= 400:
                self.fail("get run", response)
            data = response.json()
            last = data.get("status")
            if last in {"done", "failed"}:
                return data
            time.sleep(1.5)
        raise SystemExit(f"Timed out waiting for run; last status={last}")

    def upload_and_index(self) -> dict:
        assert self.workspace_id
        make_pdf(self.args.pdf)
        documents = self.ok(
            "list documents",
            self.client.get(f"/workspaces/{self.workspace_id}/documents?limit=100"),
        )
        document = next(
            (d for d in documents["items"] if d["fileName"] == self.args.pdf.name),
            None,
        )
        if not document:
            with self.args.pdf.open("rb") as handle:
                document = self.ok(
                    "upload synthetic guideline PDF",
                    self.client.post(
                        f"/workspaces/{self.workspace_id}/documents",
                        files={
                            "file": (
                                self.args.pdf.name,
                                handle,
                                "application/pdf",
                            )
                        },
                        data={
                            "society": "Live Test Society",
                            "year": "2026",
                            "guidelineStatus": "final",
                        },
                    ),
                )
            if "storageKey" in document or "parsedText" in document:
                raise SystemExit("Document response leaked storage fields")
        assert "id" in document
        self.document_id = document["id"]

        if document["status"] in {"uploaded", "failed"}:
            self.ok(
                "enqueue parse + chunk",
                self.client.post(
                    f"/workspaces/{self.workspace_id}/documents/{self.document_id}/parse"
                ),
            )
        document = self.wait_document({"review", "indexed"})
        print(
            f"OK   document status={document['status']} pages={document.get('pageCount')}"
        )

        pages = self.ok(
            "get document pages",
            self.client.get(
                f"/workspaces/{self.workspace_id}/documents/{self.document_id}/pages"
            ),
        )
        if len(pages) < 2:
            raise SystemExit("Expected at least two extracted pages")

        chunks = self.ok(
            "list chunks",
            self.client.get(
                f"/workspaces/{self.workspace_id}/chunks?documentId={self.document_id}&limit=500"
            ),
        )
        if chunks["total"] == 0:
            raise SystemExit("No chunks were created")
        print(f"     chunks={chunks['total']}")

        self.ok(
            "accept pending chunks",
            self.client.post(
                f"/workspaces/{self.workspace_id}/chunks/bulk-accept",
                json={"documentId": self.document_id},
            ),
        )
        self.ok(
            "enqueue indexing",
            self.client.post(
                f"/workspaces/{self.workspace_id}/documents/{self.document_id}/index"
            ),
        )
        document = self.wait_document({"indexed"})
        print(f"OK   document status={document['status']}")

        indexed = self.ok(
            "list indexed chunks",
            self.client.get(
                f"/workspaces/{self.workspace_id}/chunks?documentId={self.document_id}&limit=500"
            ),
        )
        statuses = {c["indexStatus"] for c in indexed["items"]}
        if statuses != {"indexed"}:
            raise SystemExit(f"Expected all chunks indexed, got {statuses}")
        print(f"     chunks indexed={len(indexed['items'])}")
        return document

    def analyze(self, message: str) -> dict:
        assert self.workspace_id
        payload: dict = {"message": message, "includeDraft": False}
        if self.args.provider:
            payload["provider"] = self.args.provider
        if self.args.model:
            payload["model"] = self.args.model
        started = self.ok(
            "start analysis",
            self.client.post(
                f"/workspaces/{self.workspace_id}/analyze", json=payload
            ),
        )
        run = self.wait_run(started["runId"])
        print(
            f"OK   run status={run['status']} provider={run['provider']} "
            f"model={run['model']}"
        )
        if run["status"] != "done":
            print(run.get("error"))
            raise SystemExit("Analysis failed")
        result = run["result"]
        verified = [item for p in result["problems"] for item in p["items"]]
        print(
            f"     problems={len(result['problems'])} verified={len(verified)} "
            f"not_covered={len(result['not_covered'])}"
        )
        if not verified:
            raise SystemExit("No verified items returned")
        citation = verified[0].get("citation", {})
        print(
            "     citation:",
            citation.get("label"),
            citation.get("section"),
            f"p.{citation.get('page')}",
            f"draft={citation.get('draft')}",
        )
        if citation.get("draft") is not False:
            raise SystemExit("Expected a final source")
        return run

    def run(self) -> None:
        self.ok("api health", self.client.get("/health"))
        self.login()
        self.workspace()
        self.upload_and_index()
        run = self.analyze(
            DEFAULT_CASE if self.args.full_case else self.args.question
        )

        # A second user must not see the first workspace.
        other_email = f"other+{int(time.time())}@{self.args.email.split('@')[1]}"
        with httpx.Client(base_url=self.args.base_url, timeout=30) as other:
            registration = other.post(
                "/auth/register",
                json={
                    "email": other_email,
                    "password": "OtherPass123!",
                    "displayName": "Other User",
                },
            )
            if registration.status_code >= 400:
                self.fail("register second user", registration)
            other.headers["Authorization"] = (
                f"Bearer {registration.json()['accessToken']}"
            )
            forbidden = other.get(f"/workspaces/{self.workspace_id}")
            if forbidden.status_code != 404:
                raise SystemExit(
                    f"Tenant isolation failed: HTTP {forbidden.status_code}"
                )
            print("OK   tenant isolation (404 for non-member)")

        print("\nLIVE TEST PASSED")
        print(f"UI login: {self.args.email} / {self.args.password}")
        print(f"Workspace: {self.args.workspace} ({self.workspace_id})")
        print(f"Document: {self.args.pdf.name} ({self.document_id})")
        print(f"Run: {run['id']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000/api/v1")
    parser.add_argument("--email", default="demo@clinicalrag.app")
    parser.add_argument("--password", default="DemoPass123!")
    parser.add_argument("--workspace", default="Live Verification Demo")
    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path("data/live-sepsis-guideline.pdf"),
        help="Synthetic guideline path; created if missing.",
    )
    parser.add_argument(
        "--question",
        default="vasopressors in septic shock",
        help="Question used for the short-form analysis.",
    )
    parser.add_argument(
        "--full-case",
        action="store_true",
        help="Run the full case instead of the short question.",
    )
    parser.add_argument(
        "--provider",
        choices=["colab", "external"],
        default=None,
        help="Override the workspace provider for this run.",
    )
    parser.add_argument("--model", default=None, help="External model override.")
    args = parser.parse_args()
    try:
        LiveTest(args).run()
    except httpx.HTTPError as exc:
        print(f"HTTP error: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
