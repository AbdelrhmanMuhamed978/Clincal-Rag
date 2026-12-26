"""Rate limiter shared by the app and route modules."""
from __future__ import annotations

from slowapi import Limiter
from slowapi.util import get_remote_address

# TEMPORARY — RAG research mode: rate limiting disabled (enabled=False).
# The route decorators stay in place; flip enabled back to True to re-enable.
limiter = Limiter(key_func=get_remote_address, default_limits=[], enabled=False)
