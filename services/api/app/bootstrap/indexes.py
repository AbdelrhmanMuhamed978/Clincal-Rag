"""Create ordinary indexes, the Atlas vector index and the optional text index.

Usage:
    python -m app.bootstrap.indexes
"""
from __future__ import annotations

import asyncio

from app.core.logging import configure_logging, get_logger
from app.db.indexes import ensure_all_indexes
from app.db.migrations import ensure_schema
from app.db.mongo import close_client, get_db, wait_for_mongo

log = get_logger("bootstrap")


async def main() -> None:
    configure_logging()
    try:
        await wait_for_mongo()
        db = get_db()
        await ensure_all_indexes(db)
        await ensure_schema(db)
        log.info("indexes_ready")
        print("Indexes are ready.")
    finally:
        await close_client()


if __name__ == "__main__":
    asyncio.run(main())
