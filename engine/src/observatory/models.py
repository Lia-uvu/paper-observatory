from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Author:
    name: str
    affiliation: str = ""


@dataclass(frozen=True)
class ItemLink:
    dst_ref: str
    link_type: str
    context: str = ""


@dataclass(frozen=True)
class NormalizedItem:
    source: str
    external_id: str
    version: str
    kind: str
    headline: str
    content: str
    canonical_url: str
    published_at: str
    updated_at: str
    authors: tuple[Author, ...] = ()
    source_tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    tldr: str = ""
    endorsement: dict[str, Any] = field(default_factory=dict)
    links: tuple[ItemLink, ...] = ()

    @property
    def item_id(self) -> str:
        return f"{self.source}:{self.external_id}"


@dataclass(frozen=True)
class QueryDefinition:
    query_id: str
    search_query: str
    tags: tuple[str, ...] = ()
    enabled: bool = True
    source: str = ""


@dataclass(frozen=True)
class FetchResult:
    items: tuple[NormalizedItem, ...]
    total_results: int
    request_url: str
    truncated: bool | None = None
