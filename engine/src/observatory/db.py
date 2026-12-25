from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .models import NormalizedItem, QueryDefinition


LATEST_SCHEMA_VERSION = 5


@dataclass(frozen=True)
class UpsertOutcome:
    inserted: bool
    updated: bool


def connect(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(f"database does not exist: {db_path}; run `observatory init` first")
    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if version != LATEST_SCHEMA_VERSION:
        conn.close()
        raise RuntimeError(
            f"database schema is v{version}, engine expects v{LATEST_SCHEMA_VERSION}; "
            "apply explicit migrations before continuing"
        )
    return conn


def initialize(db_path: Path, migrations_dir: Path) -> None:
    if db_path.exists():
        raise FileExistsError(f"database already exists: {db_path}")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        for migration in sorted(migrations_dir.glob("[0-9][0-9][0-9]-*.sql")):
            conn.executescript(migration.read_text(encoding="utf-8"))
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if version != LATEST_SCHEMA_VERSION:
            raise RuntimeError(f"migration result v{version}, expected v{LATEST_SCHEMA_VERSION}")
        conn.commit()
    except Exception:
        conn.close()
        db_path.unlink(missing_ok=True)
        raise
    finally:
        if db_path.exists():
            conn.close()


def migrate(db_path: Path, migrations_dir: Path) -> tuple[int, int, Path | None]:
    if not db_path.exists():
        raise FileNotFoundError(f"database does not exist: {db_path}; run `observatory init` first")
    probe = sqlite3.connect(db_path)
    try:
        start_version = int(probe.execute("PRAGMA user_version").fetchone()[0])
    finally:
        probe.close()
    if start_version > LATEST_SCHEMA_VERSION:
        raise RuntimeError(
            f"database schema is v{start_version}, engine only knows through v{LATEST_SCHEMA_VERSION}"
        )
    if start_version == LATEST_SCHEMA_VERSION:
        return start_version, start_version, None

    backup = db_path.with_name(f"{db_path.name}.v{start_version}.bak")
    if backup.exists():
        raise FileExistsError(f"migration backup already exists: {backup}")
    shutil.copy2(db_path, backup)
    conn = sqlite3.connect(db_path)
    try:
        for migration in sorted(migrations_dir.glob("[0-9][0-9][0-9]-*.sql")):
            target = int(migration.name.split("-", 1)[0])
            if target > start_version:
                conn.executescript(migration.read_text(encoding="utf-8"))
        end_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if end_version != LATEST_SCHEMA_VERSION:
            raise RuntimeError(f"migration result v{end_version}, expected v{LATEST_SCHEMA_VERSION}")
        violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise RuntimeError(f"migration created {len(violations)} foreign-key violation(s)")
        conn.commit()
        return start_version, end_version, backup
    except Exception:
        conn.close()
        shutil.copy2(backup, db_path)
        raise
    finally:
        try:
            conn.close()
        except Exception:
            pass


def sync_domain(
    conn: sqlite3.Connection,
    domain_id: str,
    name: str,
    description: str,
    config_path: str,
    now: str,
) -> None:
    conn.execute(
        """
        INSERT INTO domains(domain_id, name, description, config_path, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(domain_id) DO UPDATE SET
            name = excluded.name,
            description = excluded.description,
            config_path = excluded.config_path,
            updated_at = excluded.updated_at
        """,
        (domain_id, name, description, config_path, now, now),
    )


def sync_query(
    conn: sqlite3.Connection,
    domain_id: str,
    query: QueryDefinition,
    now: str,
) -> None:
    conn.execute(
        """
        INSERT INTO domain_queries(domain_id, query_id, search_query, tags_json, enabled, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(domain_id, query_id) DO UPDATE SET
            search_query = excluded.search_query,
            tags_json = excluded.tags_json,
            enabled = excluded.enabled,
            updated_at = excluded.updated_at
        """,
        (domain_id, query.query_id, query.search_query, json.dumps(query.tags), int(query.enabled), now),
    )


def _content_hash(item: NormalizedItem) -> str:
    value = "\0".join((item.headline, item.content, item.updated_at, json.dumps(item.metadata, sort_keys=True)))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def replace_item_links(
    conn: sqlite3.Connection,
    item_id: str,
    links: tuple | list,
    now: str,
) -> None:
    conn.execute("DELETE FROM item_links WHERE src_item_id = ?", (item_id,))
    if not links:
        return
    conn.executemany(
        """
        INSERT OR IGNORE INTO item_links(src_item_id, dst_ref, link_type, context, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        [(item_id, lk.dst_ref, lk.link_type, lk.context, now) for lk in links],
    )


def update_item_tldr(
    conn: sqlite3.Connection,
    item_id: str,
    tldr: str,
    s2_checked_at: str,
) -> None:
    row = conn.execute(
        "SELECT metadata_json FROM items WHERE item_id = ?",
        (item_id,),
    ).fetchone()
    if row is None:
        return
    try:
        meta = json.loads(row["metadata_json"] or "{}")
    except ValueError:
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    meta["s2_checked_at"] = s2_checked_at
    meta_json = json.dumps(meta, ensure_ascii=False, sort_keys=True)
    if tldr:
        conn.execute(
            "UPDATE items SET tldr = ?, metadata_json = ? WHERE item_id = ?",
            (tldr, meta_json, item_id),
        )
    else:
        conn.execute(
            "UPDATE items SET metadata_json = ? WHERE item_id = ?",
            (meta_json, item_id),
        )


def upsert_item(conn: sqlite3.Connection, item: NormalizedItem, seen_at: str) -> UpsertOutcome:
    existing = conn.execute(
        "SELECT headline, content, updated_at, current_version, tldr, endorsement_json FROM items WHERE item_id = ?",
        (item.item_id,),
    ).fetchone()
    metadata_json = json.dumps(item.metadata, ensure_ascii=False, sort_keys=True)
    endorsement_json = json.dumps(item.endorsement, ensure_ascii=False, sort_keys=True) if item.endorsement else "{}"
    inserted = existing is None
    updated = bool(
        existing
        and (
            item.updated_at > existing["updated_at"]
            or (
                item.updated_at == existing["updated_at"]
                and (
                    item.headline != existing["headline"]
                    or item.content != existing["content"]
                    or item.version != existing["current_version"]
                )
            )
        )
    )

    if inserted:
        conn.execute(
            """
            INSERT INTO items(
                item_id, source, external_id, kind, headline, content, canonical_url,
                published_at, updated_at, first_seen_at, last_seen_at, current_version,
                metadata_json, tldr, endorsement_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item.item_id,
                item.source,
                item.external_id,
                item.kind,
                item.headline,
                item.content,
                item.canonical_url,
                item.published_at,
                item.updated_at,
                seen_at,
                seen_at,
                item.version,
                metadata_json,
                item.tldr,
                endorsement_json,
            ),
        )
    elif updated:
        next_tldr = item.tldr if item.tldr else existing["tldr"]
        next_endorsement = endorsement_json if item.endorsement else existing["endorsement_json"]
        conn.execute(
            """
            UPDATE items
            SET headline = ?, content = ?, canonical_url = ?, published_at = ?, updated_at = ?,
                last_seen_at = ?, current_version = ?, metadata_json = ?, tldr = ?, endorsement_json = ?
            WHERE item_id = ?
            """,
            (
                item.headline,
                item.content,
                item.canonical_url,
                item.published_at,
                item.updated_at,
                seen_at,
                item.version,
                metadata_json,
                next_tldr,
                next_endorsement,
                item.item_id,
            ),
        )
    else:
        next_tldr = item.tldr if item.tldr else existing["tldr"]
        next_endorsement = endorsement_json if item.endorsement else existing["endorsement_json"]
        conn.execute(
            """
            UPDATE items
            SET last_seen_at = ?, tldr = ?, endorsement_json = ?
            WHERE item_id = ?
            """,
            (seen_at, next_tldr, next_endorsement, item.item_id),
        )

    if item.links:
        replace_item_links(conn, item.item_id, item.links, seen_at)

    conn.execute(
        """
        INSERT INTO item_versions(
            item_id, version, headline, content, updated_at, fetched_at, content_hash, metadata_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(item_id, version) DO UPDATE SET
            fetched_at = excluded.fetched_at,
            content_hash = excluded.content_hash,
            metadata_json = excluded.metadata_json
        """,
        (
            item.item_id,
            item.version,
            item.headline,
            item.content,
            item.updated_at,
            seen_at,
            _content_hash(item),
            metadata_json,
        ),
    )

    if inserted or updated:
        conn.execute("DELETE FROM item_authors WHERE item_id = ?", (item.item_id,))
        conn.executemany(
            "INSERT INTO item_authors(item_id, author_order, name, affiliation) VALUES (?, ?, ?, ?)",
            [
                (item.item_id, order, author.name, author.affiliation)
                for order, author in enumerate(item.authors, start=1)
            ],
        )
        conn.execute("DELETE FROM items_fts WHERE item_id = ?", (item.item_id,))
        conn.execute(
            "INSERT INTO items_fts(item_id, headline, content) VALUES (?, ?, ?)",
            (item.item_id, item.headline, item.content),
        )

    return UpsertOutcome(inserted=inserted, updated=updated)


def add_tag(
    conn: sqlite3.Connection,
    item_id: str,
    namespace: str,
    tag: str,
    source: str,
    now: str,
) -> None:
    conn.execute(
        """
        INSERT OR IGNORE INTO item_tags(item_id, namespace, tag, source, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (item_id, namespace, tag, source, now),
    )


def touch_domain_item(
    conn: sqlite3.Connection,
    domain_id: str,
    item_id: str,
    now: str,
) -> None:
    conn.execute(
        """
        INSERT INTO domain_items(domain_id, item_id, first_seen_at, last_seen_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(domain_id, item_id) DO UPDATE SET last_seen_at = excluded.last_seen_at
        """,
        (domain_id, item_id, now, now),
    )


def add_domain_tag(
    conn: sqlite3.Connection,
    domain_id: str,
    item_id: str,
    namespace: str,
    tag: str,
    source: str,
    now: str,
) -> None:
    conn.execute(
        """
        INSERT OR IGNORE INTO domain_item_tags(
            domain_id, item_id, namespace, tag, source, created_at
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (domain_id, item_id, namespace, tag, source, now),
    )


def record_match(
    conn: sqlite3.Connection,
    domain_id: str,
    item_id: str,
    query_id: str,
    now: str,
) -> None:
    conn.execute(
        """
        INSERT INTO domain_item_matches(
            domain_id, item_id, query_id, first_matched_at, last_matched_at
        ) VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(domain_id, item_id, query_id) DO UPDATE SET
            last_matched_at = excluded.last_matched_at
        """,
        (domain_id, item_id, query_id, now, now),
    )


def last_successful_until(conn: sqlite3.Connection, source: str, domain_id: str) -> str | None:
    row = conn.execute(
        """
        SELECT MAX(until_at) AS until_at
        FROM fetch_runs
        WHERE source = ? AND domain_id = ? AND status = 'success'
        """,
        (source, domain_id),
    ).fetchone()
    return str(row["until_at"]) if row and row["until_at"] else None
