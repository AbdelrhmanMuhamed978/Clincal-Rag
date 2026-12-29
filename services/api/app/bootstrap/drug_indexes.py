"""Create indexes for the SEPARATE drug database (default clinical_drugs).

Usage:
    python -m app.bootstrap.drug_indexes

Never touches clinical_rag collections or indexes.
"""
from __future__ import annotations

import asyncio

from app.core.logging import configure_logging, get_logger
from app.db.indexes import ensure_all_drug_indexes
from app.db.mongo import close_client, wait_for_mongo
from app.repositories.drugs import get_drug_db

log = get_logger("drug-bootstrap")


async def main() -> None:
    configure_logging()
    try:
        await wait_for_mongo()
        db = get_drug_db()
        await ensure_all_drug_indexes(db)
        log.info("drug_indexes_ready", database=db.name)
        print(f"Drug indexes are ready in {db.name}.")
    finally:
        await close_client()


if __name__ == "__main__":
    asyncio.run(main())
