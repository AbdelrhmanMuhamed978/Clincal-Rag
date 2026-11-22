"""Seed the bundled deterministic rules into one or all workspaces.

Usage:
    python -m app.bootstrap.seed_rules [workspace_id]
"""
from __future__ import annotations

import asyncio
import sys

from app.core.logging import configure_logging
from app.db.mongo import close_client, get_db, wait_for_mongo
from app.repositories import content
from app.services.workspaces import load_seed_rules


async def main() -> None:
    configure_logging()
    workspace_id = sys.argv[1] if len(sys.argv) > 1 else None
    try:
        await wait_for_mongo()
        db = get_db()
        rules = load_seed_rules()
        if workspace_id:
            count = await content.seed_rules(db, workspace_id, rules)
            print(f"Seeded {count} rules into workspace {workspace_id}")
            return
        workspaces = await db.workspaces.find({}, {"_id": 1}).to_list(length=None)
        for workspace in workspaces:
            count = await content.seed_rules(db, workspace["_id"], rules)
            print(f"Workspace {workspace['_id']}: seeded {count} rules")
    finally:
        await close_client()


if __name__ == "__main__":
    asyncio.run(main())
