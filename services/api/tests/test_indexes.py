import pytest

from app.db.indexes import _wait_until_queryable


class FakeCursor:
    def __init__(self, items):
        self.items = items

    async def to_list(self, length=None):
        return self.items


class FlakyCollection:
    def __init__(self, failures: int):
        self.failures = failures
        self.calls = 0

    def list_search_indexes(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("gRPC stream establishment was cancelled")
        return FakeCursor(
            [{"name": "chunks_vector", "queryable": True, "status": "READY"}]
        )


@pytest.mark.asyncio
async def test_index_poll_retries_transient_mongot_errors():
    collection = FlakyCollection(failures=2)
    index = await _wait_until_queryable(
        collection, "chunks_vector", wait_seconds=3, poll_seconds=0.01
    )
    assert index["name"] == "chunks_vector"
    assert collection.calls == 3
