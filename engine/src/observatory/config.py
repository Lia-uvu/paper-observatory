from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .models import QueryDefinition


@dataclass(frozen=True)
class InstanceConfig:
    root: Path
    instance_id: str
    name: str
    sources: tuple[str, ...]
    kind: str
    timezone: str
    request_interval_seconds: float
    user_agent: str
    database: str
    event_time_field: str
    item_singular: str
    item_plural: str
    embedding_backend: str
    embedding_model: str
    embedding_api_base_env: str
    embedding_api_key_env: str
    tree_knn_k: int
    tree_generic_frac: float
    tree_embedding_weight: float
    tree_tag_weight: float
    tree_sem_weight: float
    tree_bib_weight: float
    tree_cite_weight: float
    tree_bib_top_k: int
    tree_bib_min_score: float
    tree_cocite_min_score: float
    tree_split_min_size: int
    tree_null_rewires: int
    tree_split_z: float
    tree_seed: int
    curator_model: str
    curator_reasoning_effort: str
    curator_timeout_seconds: int
    report_max_tokens: int
    curator_contract: Path

    @property
    def source(self) -> str:
        return self.sources[0]

    @property
    def db_path(self) -> Path:
        return self.root / "data" / self.database

    @property
    def domains_dir(self) -> Path:
        return self.root / "domains"


@dataclass(frozen=True)
class DomainConfig:
    root: Path
    domain_id: str
    name: str
    description: str
    initial_lookback_days: int
    default_max_results_per_query: int


def load_instance(path: Path) -> InstanceConfig:
    root = path.expanduser().resolve()
    raw = tomllib.loads((root / "instance.toml").read_text(encoding="utf-8"))
    event_time_field = str(raw.get("event_time_field", "published_at"))
    if event_time_field not in {"published_at", "first_seen_at", "updated_at"}:
        raise ValueError(
            "event_time_field must be published_at, first_seen_at, or updated_at"
        )
    if "sources" in raw:
        sources = tuple(str(s) for s in raw["sources"])
        if not sources:
            raise ValueError("instance.toml sources must not be empty")
    else:
        sources = (str(raw["source"]),)
    curator_contract = (root / str(raw.get("curator_contract", "curator.md"))).resolve()
    return InstanceConfig(
        root=root,
        instance_id=str(raw["id"]),
        name=str(raw["name"]),
        sources=sources,
        kind=str(raw.get("kind", "document")),
        timezone=str(raw.get("timezone", "UTC")),
        request_interval_seconds=float(raw.get("request_interval_seconds", 3.1)),
        user_agent=str(raw.get("user_agent", "observatory/0.2")),
        database=str(raw.get("database", f"{raw['id']}.db")),
        event_time_field=event_time_field,
        item_singular=str(raw.get("item_singular", "item")),
        item_plural=str(raw.get("item_plural", "items")),
        embedding_backend=str(raw.get("embedding_backend", "local")),
        embedding_model=str(raw.get("embedding_model", "allenai/specter2_base")),
        embedding_api_base_env=str(
            raw.get("embedding_api_base_env", "OBSERVATORY_EMBEDDING_API_BASE_URL")
        ),
        embedding_api_key_env=str(
            raw.get("embedding_api_key_env", "OBSERVATORY_EMBEDDING_API_KEY")
        ),
        tree_knn_k=int(raw.get("tree_knn_k", 12)),
        tree_generic_frac=float(raw.get("tree_generic_frac", 0.25)),
        tree_embedding_weight=float(raw.get("tree_embedding_weight", 1.0)),
        tree_tag_weight=float(raw.get("tree_tag_weight", 1.0)),
        tree_sem_weight=float(raw.get("tree_sem_weight", 0.45)),
        tree_bib_weight=float(raw.get("tree_bib_weight", 0.35)),
        tree_cite_weight=float(raw.get("tree_cite_weight", 0.20)),
        tree_bib_top_k=int(raw.get("tree_bib_top_k", 10)),
        tree_bib_min_score=float(raw.get("tree_bib_min_score", 0.05)),
        tree_cocite_min_score=float(raw.get("tree_cocite_min_score", 0.05)),
        tree_split_min_size=int(raw.get("tree_split_min_size", 8)),
        tree_null_rewires=int(raw.get("tree_null_rewires", 20)),
        tree_split_z=float(raw.get("tree_split_z", 2.0)),
        tree_seed=int(raw.get("tree_seed", 15)),
        curator_model=str(raw.get("curator_model", "gpt-5.6-sol")),
        curator_reasoning_effort=str(raw.get("curator_reasoning_effort", "medium")),
        curator_timeout_seconds=int(raw.get("curator_timeout_seconds", 900)),
        report_max_tokens=int(raw.get("report_max_tokens", 5000)),
        curator_contract=curator_contract,
    )


def load_domain(instance: InstanceConfig, domain_id: str) -> DomainConfig:
    root = (instance.domains_dir / domain_id).resolve()
    raw = tomllib.loads((root / "domain.toml").read_text(encoding="utf-8"))
    configured_id = str(raw["id"])
    if configured_id != domain_id:
        raise ValueError(f"domain directory {domain_id!r} contains id {configured_id!r}")
    return DomainConfig(
        root=root,
        domain_id=configured_id,
        name=str(raw["name"]),
        description=str(raw.get("description", "")),
        initial_lookback_days=int(raw.get("initial_lookback_days", 30)),
        default_max_results_per_query=int(raw.get("default_max_results_per_query", 100)),
    )


def load_queries(domain: DomainConfig) -> list[QueryDefinition]:
    raw = json.loads((domain.root / "queries.json").read_text(encoding="utf-8"))
    queries: list[QueryDefinition] = []
    seen: set[str] = set()
    for entry in raw:
        query_id = str(entry["id"])
        if query_id in seen:
            raise ValueError(f"duplicate query id: {query_id}")
        seen.add(query_id)
        queries.append(
            QueryDefinition(
                query_id=query_id,
                search_query=str(entry["search_query"]),
                tags=tuple(str(tag) for tag in entry.get("tags", [])),
                enabled=bool(entry.get("enabled", True)),
                source=str(entry.get("source", "")),
            )
        )
    return queries


def load_taxonomy(domain: DomainConfig) -> list[tuple[str, tuple[str, ...], tuple[str, ...]]]:
    path = domain.root / "taxonomy.json"
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        (
            str(entry["tag"]),
            tuple(str(pattern) for pattern in entry.get("patterns", [])),
            tuple(str(pattern) for pattern in entry.get("context_patterns", [])),
        )
        for entry in raw.get("topics", [])
    ]
