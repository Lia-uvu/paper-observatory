from __future__ import annotations

import json
import sqlite3
from typing import Any

from .config import DomainConfig, InstanceConfig
from .salience_core import (
    SalienceResult,
    compute_salience_records,
    is_peer_reviewed_venue,
    is_preprint_repo,
)

__all__ = [
    "SalienceResult",
    "apply_taste_scores",
    "compute_domain_salience",
    "is_peer_reviewed_venue",
    "is_preprint_repo",
]


def compute_domain_salience(
    conn: sqlite3.Connection,
    instance: InstanceConfig,
    domain: DomainConfig,
    *,
    snapshot_at: str,
    scored_at: str,
    cold_start_days: int = 60,
    citerank_tau_days: float = 90.0,
    rrf_k: int = 60,
) -> SalienceResult:
    """Compute Layer 2A deterministic dual-lane + RRF salience and persist to item_salience."""
    event_field = instance.event_time_field
    rows = conn.execute(
        f"""
        SELECT m.cluster_id, i.item_id, i.kind, i.{event_field} AS event_ts,
               i.endorsement_json, i.metadata_json
        FROM tree_snapshot_members m
        JOIN items i ON i.item_id = m.item_id
        WHERE m.domain_id = ? AND m.snapshot_at = ? AND m.role = 'primary'
        ORDER BY i.item_id ASC
        """,
        (domain.domain_id, snapshot_at),
    ).fetchall()

    if not rows:
        conn.execute(
            "DELETE FROM item_salience WHERE domain_id = ? AND snapshot_at = ?",
            (domain.domain_id, snapshot_at),
        )
        return SalienceResult(domain.domain_id, snapshot_at, 0, 0, 0, 0, 0)

    prev_row = conn.execute(
        """
        SELECT DISTINCT snapshot_at FROM tree_snapshots
        WHERE domain_id = ? AND snapshot_at < ?
        ORDER BY snapshot_at DESC
        LIMIT 1
        """,
        (domain.domain_id, snapshot_at),
    ).fetchone()
    prev_ids: set[str] | None = None
    if prev_row is not None:
        prev_ids = {
            str(r["item_id"])
            for r in conn.execute(
                """
                SELECT DISTINCT item_id FROM tree_snapshot_members
                WHERE domain_id = ? AND snapshot_at = ? AND role = 'primary'
                """,
                (domain.domain_id, str(prev_row["snapshot_at"])),
            ).fetchall()
        }

    items: list[dict[str, Any]] = [
        {
            "cluster_id": str(r["cluster_id"]),
            "item_id": str(r["item_id"]),
            "kind": str(r["kind"]),
            "event_ts": r["event_ts"],
            "endorsement_json": r["endorsement_json"],
            "metadata_json": r["metadata_json"],
        }
        for r in rows
    ]
    item_ids = [item["item_id"] for item in items]

    links: list[tuple[str, str]] = []
    for start in range(0, len(item_ids), 500):
        chunk = item_ids[start : start + 500]
        ph = ",".join("?" for _ in chunk)
        for lk in conn.execute(
            f"SELECT src_item_id, dst_ref FROM item_links WHERE src_item_id IN ({ph})",
            chunk,
        ).fetchall():
            links.append((str(lk["src_item_id"]), str(lk["dst_ref"])))

    # Preserve existing taste_score (if previously annotated for this domain/item).
    taste_by_item: dict[str, float] = {}
    for row in conn.execute(
        """
        SELECT item_id, taste_score
        FROM item_salience
        WHERE domain_id = ? AND taste_score IS NOT NULL
        ORDER BY CASE WHEN snapshot_at = ? THEN 1 ELSE 0 END ASC, snapshot_at ASC
        """,
        (domain.domain_id, snapshot_at),
    ).fetchall():
        taste_by_item[str(row["item_id"])] = float(row["taste_score"])

    computed = compute_salience_records(
        items,
        links,
        snapshot_at=snapshot_at,
        prev_ids=prev_ids,
        taste_by_item=taste_by_item,
        cold_start_days=cold_start_days,
        citerank_tau_days=citerank_tau_days,
        rrf_k=rrf_k,
    )

    conn.execute(
        "DELETE FROM item_salience WHERE domain_id = ? AND snapshot_at = ?",
        (domain.domain_id, snapshot_at),
    )

    conn.executemany(
        """
        INSERT INTO item_salience(
            domain_id, snapshot_at, item_id, role,
            landmark_score, challenger_score, taste_score,
            is_fresh, features_json, scored_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                domain.domain_id,
                snapshot_at,
                rec.item_id,
                rec.role,
                rec.landmark_score,
                rec.challenger_score,
                rec.taste_score,
                1 if rec.is_fresh else 0,
                json.dumps(rec.features, ensure_ascii=False, sort_keys=True),
                scored_at,
            )
            for rec in computed.records
        ],
    )

    return SalienceResult(
        domain_id=domain.domain_id,
        snapshot_at=snapshot_at,
        total=len(computed.records),
        landmarks=computed.counts["landmark"],
        challengers=computed.counts["challenger"],
        endorsed=computed.counts["endorsed"],
        unverified=computed.counts["unverified"],
    )


def apply_taste_scores(
    conn: sqlite3.Connection,
    domain_id: str,
    snapshot_at: str,
    scores: dict[str, float],
) -> int:
    """Persist clamped [0.0, 1.0] taste_score values into item_salience."""
    rows = [
        (max(0.0, min(1.0, float(score))), domain_id, snapshot_at, str(item_id))
        for item_id, score in scores.items()
    ]
    if not rows:
        return 0
    cur = conn.executemany(
        """
        UPDATE item_salience
        SET taste_score = ?
        WHERE domain_id = ? AND snapshot_at = ? AND item_id = ?
        """,
        rows,
    )
    return cur.rowcount if cur.rowcount is not None and cur.rowcount >= 0 else len(rows)
