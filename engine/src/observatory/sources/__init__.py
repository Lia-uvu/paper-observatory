"""Registry of real source adapters shipped by the Observatory engine."""

from __future__ import annotations

from collections.abc import Callable

from .arxiv import fetch_query as fetch_arxiv_query
from .lesswrong import fetch_query as fetch_lesswrong_query
from .openalex import fetch_query as fetch_openalex_query


def fetcher(source: str) -> Callable:
    adapters = {
        "arxiv": fetch_arxiv_query,
        "openalex": fetch_openalex_query,
        "lesswrong": fetch_lesswrong_query,
    }
    try:
        return adapters[source]
    except KeyError as exc:
        raise ValueError(
            f"unsupported source adapter {source!r}; add an adapter only with a real instance"
        ) from exc
