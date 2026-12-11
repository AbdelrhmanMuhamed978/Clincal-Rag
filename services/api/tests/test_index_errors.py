import pytest

pytest.importorskip("structlog")
pytest.importorskip("pydantic_settings")

from app.services.indexing import is_retryable_index_error  # noqa: E402


@pytest.mark.parametrize(
    "message",
    [
        "Colab inference returned HTTP 429: too many requests",
        "Groq returned HTTP 503: unavailable",
        "Colab inference is unavailable: ConnectError",
        "The read operation timed out",
        "Embedding request hit a temporary network error",
    ],
)
def test_provider_outages_are_retryable(message):
    assert is_retryable_index_error(Exception(message)) is True


@pytest.mark.parametrize(
    "message",
    [
        "Embedding response count does not match input count",
        "EMBEDDING_DIM does not match the vector index dimension",
        "Superseded guidelines cannot be indexed for retrieval",
    ],
)
def test_shape_and_policy_errors_are_not_retryable(message):
    assert is_retryable_index_error(Exception(message)) is False