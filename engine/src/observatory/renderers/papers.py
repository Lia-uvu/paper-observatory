from __future__ import annotations

"""Workbench renderer for paper-like instances.

The reusable engine owns orchestration, trees, snapshots, curation, and artifact
validation. This renderer is selected by the papers instance and is the only
layer that knows about authors, arXiv categories, abstracts, and revisions.
"""

import sqlite3
from datetime import datetime

from ..config import DomainConfig


def _count(conn: sqlite3.Connection, sql: str, params: tuple[str, ...]) -> int:
    return int(conn.execute(sql, params).fetchone()[0])


def build_workbench(
    conn: sqlite3.Connection,
    domain: DomainConfig,
    *,
    since: datetime,
    until: datetime,
    created_at: str,
    tree_report: str = "",
) -> str:
    domain_id = domain.domain_id
    since_iso = since.isoformat().replace("+00:00", "Z")
    until_iso = until.isoformat().replace("+00:00", "Z")

    def window_count(time_expr: str, relevant: bool, extra: str = "") -> int:
        relevant_clause = """
          AND EXISTS (
              SELECT 1 FROM domain_item_tags relevant
              WHERE relevant.domain_id = di.domain_id
                AND relevant.item_id = i.item_id
                AND relevant.namespace = 'topic'
          )
        """ if relevant else ""
        return _count(
            conn,
            f"""
            SELECT COUNT(DISTINCT i.item_id)
            FROM domain_items di
            JOIN items i ON i.item_id = di.item_id
            WHERE di.domain_id = ?
              AND {time_expr} >= ? AND {time_expr} < ?
              {extra}
              {relevant_clause}
            """,
            (domain_id, since_iso, until_iso),
        )

    published_raw = window_count("i.published_at", False)
    published_relevant = window_count("i.published_at", True)
    discovered_raw = window_count("di.first_seen_at", False)
    discovered_relevant = window_count("di.first_seen_at", True)
    revised_raw = window_count("i.updated_at", False, "AND i.updated_at > i.published_at")
    revised_relevant = window_count("i.updated_at", True, "AND i.updated_at > i.published_at")

    status_rows = conn.execute(
        """
        SELECT status, COUNT(*) AS n
        FROM domain_items
        WHERE domain_id = ?
        GROUP BY status ORDER BY status
        """,
        (domain_id,),
    ).fetchall()
    topic_rows = conn.execute(
        """
        SELECT t.tag, COUNT(DISTINCT t.item_id) AS n
        FROM domain_item_tags t
        JOIN items i ON i.item_id = t.item_id
        WHERE t.domain_id = ? AND t.namespace = 'topic'
          AND i.published_at >= ? AND i.published_at < ?
        GROUP BY t.tag
        ORDER BY n DESC, t.tag
        """,
        (domain_id, since_iso, until_iso),
    ).fetchall()
    category_rows = conn.execute(
        """
        SELECT t.tag, COUNT(DISTINCT t.item_id) AS n
        FROM item_tags t
        JOIN items i ON i.item_id = t.item_id
        JOIN domain_items di ON di.item_id = i.item_id AND di.domain_id = ?
        WHERE t.namespace = 'arxiv.category'
          AND i.published_at >= ? AND i.published_at < ?
          AND EXISTS (
              SELECT 1 FROM domain_item_tags relevant
              WHERE relevant.domain_id = di.domain_id
                AND relevant.item_id = i.item_id
                AND relevant.namespace = 'topic'
          )
        GROUP BY t.tag
        ORDER BY n DESC, t.tag
        LIMIT 12
        """,
        (domain_id, since_iso, until_iso),
    ).fetchall()
    recent_rows = conn.execute(
        """
        SELECT i.item_id, i.headline, i.content, i.published_at, i.updated_at,
               i.canonical_url, di.status,
               (
                   SELECT group_concat(name, '; ')
                   FROM item_authors a WHERE a.item_id = i.item_id
                   ORDER BY author_order
               ) AS authors,
               (
                   SELECT group_concat(tag, ', ')
                   FROM domain_item_tags t
                   WHERE t.domain_id = di.domain_id AND t.item_id = i.item_id
                     AND t.namespace = 'topic'
               ) AS topics,
               (
                   SELECT group_concat(query_id, ', ')
                   FROM domain_item_matches m
                   WHERE m.domain_id = di.domain_id AND m.item_id = i.item_id
               ) AS queries
        FROM domain_items di
        JOIN items i ON i.item_id = di.item_id
        WHERE di.domain_id = ?
          AND i.published_at >= ? AND i.published_at < ?
        ORDER BY i.published_at DESC, i.item_id
        LIMIT 100
        """,
        (domain_id, since_iso, until_iso),
    ).fetchall()

    lines = [
        f"# {domain.name} weekly workbench (model-only)",
        "",
        f"窗口：{since_iso} → {until_iso}",
        f"生成：{created_at}",
        "",
        "## Window facts",
        "",
        f"- 本窗口首次发表：taxonomy 命中 {published_relevant} / domain 候选 {published_raw}",
        f"- 本窗口首次发现：taxonomy 命中 {discovered_relevant} / domain 候选 {discovered_raw}",
        f"- 本窗口出现更新：taxonomy 命中 {revised_relevant} / domain 候选 {revised_raw}",
        "- 当前状态：" + (", ".join(f"{row['status']}={row['n']}" for row in status_rows) or "无记录"),
        "",
        "## Deterministic topic map",
        "",
    ]
    lines.extend(f"- {row['tag']}: {row['n']}" for row in topic_rows)
    if not topic_rows:
        lines.append("- 无")
    lines.extend(["", "## arXiv categories (taxonomy hits)", ""])
    lines.extend(f"- {row['tag']}: {row['n']}" for row in category_rows)
    if not category_rows:
        lines.append("- 无")
    if tree_report.strip():
        lines.extend(["", tree_report.strip(), ""])
    lines.extend(["", "## Current-window raw candidates and abstracts", ""])
    for row in recent_rows:
        revision = "revision in window" if row["updated_at"] > row["published_at"] else "v1/no observed revision"
        lines.extend(
            [
                f"### [{row['headline']}]({row['canonical_url']})",
                "",
                f"- ID: `{row['item_id']}`",
                f"- Published: {row['published_at']} · Updated: {row['updated_at']} · {revision}",
                f"- Status: {row['status']}",
                f"- Authors: {row['authors'] or 'unknown'}",
                f"- Queries: {row['queries'] or 'none'}",
                f"- Taxonomy topics: {row['topics'] or 'none'}",
                "",
                row["content"],
                "",
            ]
        )
    if not recent_rows:
        lines.append("- 无")
    lines.extend(
        [
            "",
            "> MODEL-ONLY MATERIAL. Domain candidates are query hits; taxonomy hits are deterministic screening, not confirmed relevance. Do not publish this file as the weekly brief. Curate abstracts in batch, inspect shortlisted PDFs, then write reports/<domain>/ independently.",
            "",
        ]
    )
    return "\n".join(lines)
