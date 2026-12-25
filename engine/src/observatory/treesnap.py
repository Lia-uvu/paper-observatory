from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import Any

from .config import DomainConfig, InstanceConfig
from .treesnap_core import render_tree_report_pure


def render_tree_report(
    conn: sqlite3.Connection,
    instance: InstanceConfig,
    domain: DomainConfig,
    *,
    since: datetime,
    until: datetime,
    snapshot_at: str,
) -> str:
    """Neroli-aligned XML sparse-time-histogram panoramic domain tree.

    Reads Layer 2A salience scores and roles from `item_salience` (degrading
    gracefully if the snapshot has not been scored yet), uses snapshot diff
    to highlight fresh items as ✦, and ranks ★ landmarks / ✦ challengers via
    their respective salience axes.
    """
    snapshots = [
        str(row["snapshot_at"])
        for row in conn.execute(
            """
            SELECT DISTINCT snapshot_at FROM tree_snapshots
            WHERE domain_id = ? AND snapshot_at <= ?
            ORDER BY snapshot_at
            """,
            (domain.domain_id, snapshot_at),
        ).fetchall()
    ]
    if snapshot_at not in snapshots:
        return "（本窗口没有周树快照）\n"

    previous = snapshots[-2] if len(snapshots) >= 2 else None
    baseline_ids: set[str] | None = None
    if previous:
        baseline_ids = {
            str(r["item_id"])
            for r in conn.execute(
                """
                SELECT DISTINCT item_id FROM tree_snapshot_members
                WHERE domain_id = ? AND snapshot_at = ? AND role = 'primary'
                """,
                (domain.domain_id, previous),
            ).fetchall()
        }

    cluster_rows_raw = conn.execute(
        """
        SELECT cluster_id, parent_cluster_id, level, summary
        FROM tree_snapshots
        WHERE domain_id = ? AND snapshot_at = ?
        ORDER BY cluster_id
        """,
        (domain.domain_id, snapshot_at),
    ).fetchall()
    if not cluster_rows_raw:
        return f"（{snapshot_at[:10]} 尚无聚类树数据）\n"

    cluster_rows: list[dict[str, Any]] = [
        {
            "cluster_id": str(row["cluster_id"]),
            "parent_cluster_id": row["parent_cluster_id"],
            "level": int(row["level"]),
            "summary": str(row["summary"]),
        }
        for row in cluster_rows_raw
    ]

    event_field = instance.event_time_field
    member_rows_raw = conn.execute(
        f"""
        SELECT m.cluster_id, i.item_id, i.kind, i.headline, i.tldr,
               i.published_at, i.updated_at, i.first_seen_at,
               i.endorsement_json, i.metadata_json
        FROM tree_snapshot_members m
        JOIN items i ON i.item_id = m.item_id
        WHERE m.domain_id = ? AND m.snapshot_at = ? AND m.role = 'primary'
        ORDER BY i.{event_field} ASC, i.item_id ASC
        """,
        (domain.domain_id, snapshot_at),
    ).fetchall()
    if not member_rows_raw:
        return f"（{snapshot_at[:10]} 快照中尚无成员卡）\n"

    member_rows: list[dict[str, Any]] = [
        {
            "cluster_id": str(r["cluster_id"]),
            "item_id": str(r["item_id"]),
            "kind": str(r["kind"]),
            "headline": str(r["headline"]),
            "tldr": str(r["tldr"] or ""),
            "event_ts": str(r[event_field]),
            "endorsement_json": r["endorsement_json"],
            "metadata_json": r["metadata_json"],
        }
        for r in member_rows_raw
    ]

    sal_by_id: dict[str, dict[str, Any]] = {}
    try:
        for sr in conn.execute(
            """
            SELECT item_id, role, landmark_score, challenger_score, taste_score,
                   is_fresh, features_json
            FROM item_salience
            WHERE domain_id = ? AND snapshot_at = ?
            """,
            (domain.domain_id, snapshot_at),
        ).fetchall():
            sal_by_id[str(sr["item_id"])] = {
                "role": sr["role"],
                "landmark_score": sr["landmark_score"],
                "challenger_score": sr["challenger_score"],
                "taste_score": sr["taste_score"],
                "is_fresh": sr["is_fresh"],
                "features_json": sr["features_json"],
            }
    except sqlite3.OperationalError:
        pass

    ignored_ids: set[str] = set()
    pinned_ids: set[str] = set()
    try:
        for tr in conn.execute(
            """
            SELECT DISTINCT item_id, tag
            FROM domain_item_tags
            WHERE domain_id = ? AND namespace = 'curation' AND tag IN ('ignored', 'pinned')
            """,
            (domain.domain_id,),
        ).fetchall():
            if tr["tag"] == "ignored":
                ignored_ids.add(str(tr["item_id"]))
            elif tr["tag"] == "pinned":
                pinned_ids.add(str(tr["item_id"]))
    except sqlite3.OperationalError:
        pass
    ignored_ids -= pinned_ids

    settled_cache: list[dict[str, Any]] = []
    settled_path = instance.root / "workbench" / domain.domain_id / "settled-cards.json"
    if settled_path.exists():
        try:
            raw_sc = json.loads(settled_path.read_text(encoding="utf-8"))
            if isinstance(raw_sc, list):
                settled_cache = [x for x in raw_sc if isinstance(x, dict)]
        except (OSError, ValueError):
            settled_cache = []

    secondary_members: list[tuple[str, str]] = []
    try:
        for sr in conn.execute(
            """
            SELECT item_id, cluster_id FROM tree_snapshot_members
            WHERE domain_id = ? AND snapshot_at = ? AND role = 'secondary'
            """,
            (domain.domain_id, snapshot_at),
        ).fetchall():
            secondary_members.append((str(sr["item_id"]), str(sr["cluster_id"])))
    except sqlite3.OperationalError:
        pass

    all_item_ids = [r["item_id"] for r in member_rows]
    item_links: list[tuple[str, str]] = []
    try:
        for start in range(0, len(all_item_ids), 500):
            chunk = all_item_ids[start : start + 500]
            ph = ",".join("?" for _ in chunk)
            for lk in conn.execute(
                f"SELECT src_item_id, dst_ref FROM item_links WHERE src_item_id IN ({ph})",
                chunk,
            ).fetchall():
                item_links.append((str(lk["src_item_id"]), str(lk["dst_ref"])))
    except sqlite3.OperationalError:
        pass

    return render_tree_report_pure(
        domain_id=domain.domain_id,
        timezone_name=instance.timezone,
        since=since,
        until=until,
        snapshot_at=snapshot_at,
        previous_snapshot_at=previous,
        cluster_rows=cluster_rows,
        member_rows=member_rows,
        sal_by_id=sal_by_id,
        baseline_ids=baseline_ids,
        ignored_ids=ignored_ids,
        pinned_ids=pinned_ids,
        settled_cache=settled_cache,
        secondary_members=secondary_members,
        item_links=item_links,
    )
