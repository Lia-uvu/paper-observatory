from __future__ import annotations

import sqlite3
from datetime import datetime

from ..config import DomainConfig, InstanceConfig
from .papers import build_workbench as build_papers_workbench


def build_workbench(
    conn: sqlite3.Connection,
    instance: InstanceConfig,
    domain: DomainConfig,
    *,
    since: datetime,
    until: datetime,
    created_at: str,
    tree_report: str = "",
) -> str:
    if instance.kind == "paper":
        return build_papers_workbench(
            conn,
            domain,
            since=since,
            until=until,
            created_at=created_at,
            tree_report=tree_report,
        )
    raise ValueError(
        f"instance kind {instance.kind!r} has no workbench renderer; "
        "add one only when that real instance is implemented"
    )
