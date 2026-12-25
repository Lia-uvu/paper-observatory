from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import db
from .config import DomainConfig, InstanceConfig, load_domain, load_instance, load_queries, load_taxonomy
from .curation import run_curator
from .renderers import build_workbench
from .renderers.editorial import (
    existing_note_ids,
    format_item_badge,
    note_path_for,
    render_inspect_pack,
    render_read_card_prompt,
    render_scan_pack,
    safe_item_filename,
)
from .salience import compute_domain_salience
from .sources import fetcher
from .sources import external as external_source
from .sources import openalex as openalex_source
from .sources import semanticscholar as s2_source
from .tagging import compile_rules, topic_tags
from .tree import backfill_weekly_snapshots, build_domain_tree
from .treesnap import render_tree_report


ENGINE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = ENGINE_ROOT.parent
MIGRATIONS_DIR = ENGINE_ROOT / "migrations"


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def iso_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_time(value: str) -> datetime:
    text = value.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def resolve_window(
    conn: sqlite3.Connection | None,
    source_name: str,
    domain: DomainConfig,
    since_arg: str | None,
    until_arg: str | None,
) -> tuple[datetime, datetime]:
    until = parse_time(until_arg) if until_arg else utc_now()
    if since_arg:
        since = parse_time(since_arg)
    elif conn is not None:
        waterline = db.last_successful_until(conn, source_name, domain.domain_id)
        since = parse_time(waterline) - timedelta(days=1) if waterline else until - timedelta(
            days=domain.initial_lookback_days
        )
    else:
        since = until - timedelta(days=domain.initial_lookback_days)
    if since >= until:
        raise ValueError(f"since must be before until: {iso_utc(since)} >= {iso_utc(until)}")
    return since, until


def _sync_domain_contract(
    conn: sqlite3.Connection,
    instance: InstanceConfig,
    domain: DomainConfig,
    now: str,
) -> None:
    config_path = str(domain.root.relative_to(instance.root) / "domain.toml")
    db.sync_domain(
        conn,
        domain.domain_id,
        domain.name,
        domain.description,
        config_path,
        now,
    )
    queries = load_queries(domain)
    configured_ids = {query.query_id for query in queries}
    stale_ids = {
        str(row["query_id"])
        for row in conn.execute(
            "SELECT query_id FROM domain_queries WHERE domain_id = ?",
            (domain.domain_id,),
        ).fetchall()
    } - configured_ids
    for query_id in stale_ids:
        conn.execute(
            """
            DELETE FROM domain_item_tags
            WHERE domain_id = ? AND namespace = 'query' AND source = ?
            """,
            (domain.domain_id, query_id),
        )
        conn.execute(
            "DELETE FROM domain_queries WHERE domain_id = ? AND query_id = ?",
            (domain.domain_id, query_id),
        )
    for query in queries:
        db.sync_query(conn, domain.domain_id, query, now)


def _configured_domains(instance: InstanceConfig) -> list[DomainConfig]:
    return [
        load_domain(instance, path.parent.name)
        for path in sorted(instance.domains_dir.glob("*/domain.toml"))
    ]


def cmd_init(args: argparse.Namespace) -> int:
    instance = load_instance(args.instance)
    db.initialize(instance.db_path, MIGRATIONS_DIR)
    conn = db.connect(instance.db_path)
    try:
        now = iso_utc(utc_now())
        for domain in _configured_domains(instance):
            _sync_domain_contract(conn, instance, domain, now)
        conn.commit()
    finally:
        conn.close()
    print(f"initialized {instance.instance_id}: {instance.db_path}")
    return 0


def cmd_migrate(args: argparse.Namespace) -> int:
    instance = load_instance(args.instance)
    start, end, backup = db.migrate(instance.db_path, MIGRATIONS_DIR)
    conn = db.connect(instance.db_path)
    try:
        now = iso_utc(utc_now())
        for domain in _configured_domains(instance):
            _sync_domain_contract(conn, instance, domain, now)
        conn.commit()
    finally:
        conn.close()
    if backup is None:
        print(f"already current: v{end} {instance.db_path}")
    else:
        print(f"migrated v{start} -> v{end}: {instance.db_path}")
        print(f"backup: {backup}")
    return 0


def _apply_item(
    conn: sqlite3.Connection,
    item,
    *,
    domain_id: str,
    query,
    rules,
    now: str,
) -> db.UpsertOutcome:
    outcome = db.upsert_item(conn, item, now)
    db.touch_domain_item(conn, domain_id, item.item_id, now)
    if query is not None:
        db.record_match(conn, domain_id, item.item_id, query.query_id, now)
    tag_ns = "arxiv.category" if item.source == "arxiv" else f"{item.source}.topic"
    for tag in item.source_tags:
        db.add_tag(conn, item.item_id, tag_ns, tag, item.source, now)
    if query is not None:
        for tag in query.tags:
            db.add_domain_tag(conn, domain_id, item.item_id, "query", tag, query.query_id, now)
    for tag in topic_tags(item.headline, item.content, rules):
        db.add_domain_tag(conn, domain_id, item.item_id, "topic", tag, "taxonomy.json", now)
    return outcome


def _resolve_passive_links(
    conn: sqlite3.Connection,
    instance: InstanceConfig,
    domain: DomainConfig,
    rules,
    now: str,
    *,
    max_items: int = 100,
) -> int:
    """Passively ingest OpenAlex/Zenodo targets cited by main corpus (>=2 cites) or LW links."""
    rows = conn.execute(
        """
        SELECT l.dst_ref,
               MAX(CASE WHEN l.src_item_id LIKE 'lesswrong:%' THEN 1 ELSE 0 END) AS from_lw,
               COUNT(DISTINCT l.src_item_id) AS cite_cnt
        FROM item_links l
        JOIN domain_items di ON di.item_id = l.src_item_id AND di.domain_id = ?
        LEFT JOIN items existing ON existing.item_id = l.dst_ref
        WHERE existing.item_id IS NULL
          AND (l.dst_ref LIKE 'openalex:%' OR l.dst_ref LIKE 'zenodo:%')
        GROUP BY l.dst_ref
        HAVING from_lw = 1 OR cite_cnt >= 2
        ORDER BY from_lw DESC, cite_cnt DESC, l.dst_ref ASC
        LIMIT ?
        """,
        (domain.domain_id, max_items),
    ).fetchall()
    oa_ids = [str(r["dst_ref"]) for r in rows if str(r["dst_ref"]).startswith("openalex:")]
    zen_dois = [
        f"10.5281/zenodo.{str(r['dst_ref']).split(':', 1)[1]}"
        for r in rows
        if str(r["dst_ref"]).startswith("zenodo:")
    ]
    fetched: list = []
    if oa_ids:
        fetched.extend(
            openalex_source.fetch_works_by_ids(
                oa_ids, user_agent=instance.user_agent, kind=instance.kind, allow_pure_zenodo=True
            )
        )
    if zen_dois:
        fetched.extend(
            openalex_source.fetch_works_by_dois(
                zen_dois, user_agent=instance.user_agent, kind=instance.kind, allow_pure_zenodo=True
            )
        )
    inserted = 0
    for item in fetched:
        outcome = _apply_item(
            conn,
            item,
            domain_id=domain.domain_id,
            query=None,
            rules=rules,
            now=now,
        )
        db.add_domain_tag(
            conn, domain.domain_id, item.item_id, "query", "passive-ingest", "passive-links", now
        )
        inserted += int(outcome.inserted)
    conn.commit()
    return inserted


def cmd_fetch(args: argparse.Namespace) -> int:
    instance = load_instance(args.instance)
    domain = load_domain(instance, args.domain)
    queries = [query for query in load_queries(domain) if query.enabled]
    rules = compile_rules(load_taxonomy(domain))
    max_results = args.max_results or domain.default_max_results_per_query
    conn = None if args.dry_run else db.connect(instance.db_path)
    try:
        if args.dry_run:
            return _dry_run_fetch(instance, domain, queries, args.since, args.until, max_results)

        assert conn is not None
        now = iso_utc(utc_now())
        _sync_domain_contract(conn, instance, domain, now)

        by_source: dict[str, list] = {}
        for query in queries:
            src_name = query.source or instance.source
            by_source.setdefault(src_name, []).append(query)

        overall_ok = True
        total_fetched = 0
        total_inserted = 0
        total_updated = 0

        for source_name, source_queries in by_source.items():
            fetch_query = fetcher(source_name)
            since, until = resolve_window(conn, source_name, domain, args.since, args.until)
            print(
                f"[{source_name}] window {iso_utc(since)} -> {iso_utc(until)}; "
                f"{len(source_queries)} queries"
            )
            run_id = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO fetch_runs(
                    run_id, domain_id, source, started_at, status, since_at, until_at, query_count
                ) VALUES (?, ?, ?, ?, 'running', ?, ?, ?)
                """,
                (
                    run_id,
                    domain.domain_id,
                    source_name,
                    now,
                    iso_utc(since),
                    iso_utc(until),
                    len(source_queries),
                ),
            )
            conn.commit()

            fetched_count = 0
            inserted_count = 0
            updated_count = 0
            errors: list[str] = []
            for index, query in enumerate(source_queries):
                if index:
                    time.sleep(instance.request_interval_seconds)
                print(f"[{index + 1}/{len(source_queries)}] {query.query_id}", flush=True)
                try:
                    result = fetch_query(
                        query.search_query,
                        since=since,
                        until=until,
                        max_results=max_results,
                        user_agent=instance.user_agent,
                        kind="blog" if source_name == "lesswrong" else instance.kind,
                    )
                    for item in result.items:
                        outcome = _apply_item(
                            conn,
                            item,
                            domain_id=domain.domain_id,
                            query=query,
                            rules=rules,
                            now=now,
                        )
                        fetched_count += 1
                        inserted_count += int(outcome.inserted)
                        updated_count += int(outcome.updated)
                    truncated = (
                        result.truncated
                        if result.truncated is not None
                        else result.total_results > len(result.items)
                    )
                    truncation_message = (
                        f"query truncated: returned {len(result.items)} of {result.total_results}"
                        if truncated
                        else ""
                    )
                    conn.execute(
                        """
                        INSERT INTO fetch_run_queries(
                            run_id, query_id, request_url, total_results, returned_count, status, error
                        ) VALUES (?, ?, ?, ?, ?, 'success', ?)
                        """,
                        (
                            run_id,
                            query.query_id,
                            result.request_url,
                            result.total_results,
                            len(result.items),
                            truncation_message,
                        ),
                    )
                    conn.commit()
                    if truncated:
                        errors.append(f"{query.query_id}: {truncation_message}")
                    suffix = " (truncated; run will not advance waterline)" if truncated else ""
                    print(f"  {len(result.items)} kept (source total {result.total_results}){suffix}")
                except Exception as exc:
                    message = f"{query.query_id}: {type(exc).__name__}: {exc}"
                    errors.append(message)
                    conn.execute(
                        """
                        INSERT INTO fetch_run_queries(
                            run_id, query_id, request_url, returned_count, status, error
                        ) VALUES (?, ?, '', 0, 'error', ?)
                        """,
                        (run_id, query.query_id, message),
                    )
                    conn.commit()
                    print(f"  ERROR {message}", file=sys.stderr)

            finished = iso_utc(utc_now())
            status = "success" if not errors else ("partial" if fetched_count else "error")
            conn.execute(
                """
                UPDATE fetch_runs
                SET finished_at = ?, status = ?, fetched_count = ?, inserted_count = ?,
                    updated_count = ?, error = ?
                WHERE run_id = ?
                """,
                (finished, status, fetched_count, inserted_count, updated_count, "\n".join(errors), run_id),
            )
            conn.commit()
            total_fetched += fetched_count
            total_inserted += inserted_count
            total_updated += updated_count
            if status != "success":
                overall_ok = False
            print(
                f"run {status} [{source_name}]: domain={domain.domain_id} fetched={fetched_count} "
                f"inserted={inserted_count} updated={updated_count}"
            )

        if getattr(args, "resolve_passive", False):
            passive_inserted = _resolve_passive_links(conn, instance, domain, rules, now)
            print(f"passive-ingest: inserted={passive_inserted}")

        if getattr(args, "enrich_s2", False):
            s2_stats = s2_source.enrich_domain_tldrs(
                conn, domain.domain_id, user_agent=instance.user_agent
            )
            print(
                f"s2-enrich: checked={s2_stats['checked']} filled={s2_stats['filled']} "
                f"missing={s2_stats['missing']} skipped_no_key={s2_stats['skipped_no_key']}"
                + (f" error={s2_stats['error']}" if s2_stats["error"] else "")
            )

        print(
            f"fetch summary: domain={domain.domain_id} fetched={total_fetched} "
            f"inserted={total_inserted} updated={total_updated} db={instance.db_path}"
        )
        return 0 if overall_ok else 1
    finally:
        if conn is not None:
            conn.close()


def _dry_run_fetch(instance, domain, queries, since_arg, until_arg, max_results) -> int:
    total = 0
    errors: list[str] = []
    for index, query in enumerate(queries):
        source_name = query.source or instance.source
        fetch_query = fetcher(source_name)
        since, until = resolve_window(None, source_name, domain, since_arg, until_arg)
        if index:
            time.sleep(instance.request_interval_seconds)
        try:
            result = fetch_query(
                query.search_query,
                since=since,
                until=until,
                max_results=max_results,
                user_agent=instance.user_agent,
                kind="blog" if source_name == "lesswrong" else instance.kind,
            )
        except Exception as exc:
            message = f"{query.query_id}: {type(exc).__name__}: {exc}"
            errors.append(message)
            print(f"[{query.query_id}] ERROR {message}", file=sys.stderr)
            continue
        total += len(result.items)
        print(f"[{source_name}:{query.query_id}] {len(result.items)}/{result.total_results}")
        for item in result.items[:3]:
            print(f"  {item.external_id} {item.headline}")
    print(
        f"dry run returned {total} query-item matches; "
        f"errors={len(errors)}; database unchanged"
    )
    return 0 if not errors else 1


def cmd_enrich(args: argparse.Namespace) -> int:
    instance = load_instance(args.instance)
    domain = load_domain(instance, args.domain)
    conn = db.connect(instance.db_path)
    try:
        stats = s2_source.enrich_domain_tldrs(
            conn,
            domain.domain_id,
            user_agent=instance.user_agent,
            batch_size=args.batch_size,
            max_items=args.limit,
            force=args.force,
        )
        print(
            f"enrich {domain.domain_id}: candidates={stats['candidates']} "
            f"checked={stats['checked']} filled={stats['filled']} "
            f"missing={stats['missing']} skipped_no_key={stats['skipped_no_key']}"
        )
        if stats["error"]:
            print(f"enrich warning: {stats['error']}", file=sys.stderr)
        return 0
    finally:
        conn.close()


def cmd_retag(args: argparse.Namespace) -> int:
    instance = load_instance(args.instance)
    domain = load_domain(instance, args.domain)
    rules = compile_rules(load_taxonomy(domain))
    conn = db.connect(instance.db_path)
    try:
        now = iso_utc(utc_now())
        _sync_domain_contract(conn, instance, domain, now)
        rows = conn.execute(
            """
            SELECT i.item_id, i.headline, i.content
            FROM domain_items di JOIN items i ON i.item_id = di.item_id
            WHERE di.domain_id = ?
            """,
            (domain.domain_id,),
        ).fetchall()
        tagged = 0
        for row in rows:
            desired = topic_tags(row["headline"], row["content"], rules)
            existing = {
                str(tag_row["tag"])
                for tag_row in conn.execute(
                    """
                    SELECT tag FROM domain_item_tags
                    WHERE domain_id = ? AND item_id = ?
                      AND namespace = 'topic' AND source = 'taxonomy.json'
                    """,
                    (domain.domain_id, row["item_id"]),
                ).fetchall()
            }
            for tag in desired - existing:
                db.add_domain_tag(
                    conn,
                    domain.domain_id,
                    row["item_id"],
                    "topic",
                    tag,
                    "taxonomy.json",
                    now,
                )
            for tag in existing - desired:
                conn.execute(
                    """
                    DELETE FROM domain_item_tags
                    WHERE domain_id = ? AND item_id = ? AND namespace = 'topic'
                      AND tag = ? AND source = 'taxonomy.json'
                    """,
                    (domain.domain_id, row["item_id"], tag),
                )
            tagged += len(desired)
        conn.commit()
        print(f"retagged {len(rows)} {domain.domain_id} items with {tagged} topic assignments")
        return 0
    finally:
        conn.close()


def cmd_workbench(args: argparse.Namespace) -> int:
    instance = load_instance(args.instance)
    domain = load_domain(instance, args.domain)
    conn = db.connect(instance.db_path)
    try:
        until = parse_time(args.until) if args.until else utc_now()
        since = parse_time(args.since) if args.since else until - timedelta(days=args.days)
        body, tree_stats = _prepare_workbench(conn, instance, domain, since, until)
        print(body)
        if args.write:
            workbench_dir = instance.root / "workbench" / domain.domain_id
            workbench_dir.mkdir(parents=True, exist_ok=True)
            filename = f"{until.astimezone(timezone.utc).date().isoformat()}.md"
            output = workbench_dir / filename
            output.write_text(body, encoding="utf-8")
            print(f"\nwrote {output}")
        print(
            f"\ntree {tree_stats.domain_id}: items={tree_stats.items} "
            f"edges={tree_stats.edges} clusters={tree_stats.clusters} "
            f"leaves={tree_stats.leaves} snapshot={tree_stats.snapshot_at}"
        )
        conn.commit()
        return 0
    finally:
        conn.close()


def _prepare_workbench(
    conn: sqlite3.Connection,
    instance: InstanceConfig,
    domain: DomainConfig,
    since: datetime,
    until: datetime,
) -> tuple[str, object]:
    created_at = iso_utc(utc_now())
    _sync_domain_contract(conn, instance, domain, created_at)
    snapshot_at = iso_utc(until)
    tree_stats = build_domain_tree(
        conn,
        instance,
        domain,
        cutoff=snapshot_at,
        built_at=created_at,
    )
    compute_domain_salience(
        conn,
        instance,
        domain,
        snapshot_at=snapshot_at,
        scored_at=created_at,
    )
    conn.commit()
    tree_report = render_tree_report(
        conn,
        instance,
        domain,
        since=since,
        until=until,
        snapshot_at=snapshot_at,
    )
    body = build_workbench(
        conn,
        instance,
        domain,
        since=since,
        until=until,
        created_at=created_at,
        tree_report=tree_report,
    )
    return body, tree_stats


def cmd_curate(args: argparse.Namespace) -> int:
    instance = load_instance(args.instance)
    domain = load_domain(instance, args.domain)
    conn = db.connect(instance.db_path)
    try:
        until = parse_time(args.until) if args.until else utc_now()
        since = parse_time(args.since) if args.since else until - timedelta(days=args.days)
        body, tree_stats = _prepare_workbench(conn, instance, domain, since, until)
        snapshot_at = iso_utc(until)
        workbench_dir = instance.root / "workbench" / domain.domain_id
        workbench_dir.mkdir(parents=True, exist_ok=True)
        workbench_path = workbench_dir / f"{snapshot_at[:10]}.md"
        workbench_path.write_text(body, encoding="utf-8")
        result = run_curator(
            conn,
            instance,
            domain,
            snapshot_at=snapshot_at,
            since_at=iso_utc(since),
            workbench_body=body,
        )
        print(
            f"curated {domain.domain_id}: report={result.report_path} "
            f"chars={result.report_chars} status_updates={result.status_updates} "
            f"tree_items={tree_stats.items} tree_leaves={tree_stats.leaves} "
            f"run={result.run_id}"
        )
        return 0
    finally:
        conn.close()


def cmd_weekly(args: argparse.Namespace) -> int:
    instance = load_instance(args.instance)
    domains = args.domain or [domain.domain_id for domain in _configured_domains(instance)]
    failures: list[str] = []
    for domain_id in domains:
        print(f"== {domain_id}: fetch ==")
        fetch_args = argparse.Namespace(
            instance=args.instance,
            domain=domain_id,
            since=args.since,
            until=args.until,
            max_results=args.max_results,
            dry_run=False,
        )
        if cmd_fetch(fetch_args) != 0:
            failures.append(f"{domain_id}: fetch failed or partial")
            continue
        print(f"== {domain_id}: tree + workbench + curator ==")
        curate_args = argparse.Namespace(
            instance=args.instance,
            domain=domain_id,
            since=args.since,
            until=args.until,
            days=args.days,
        )
        try:
            cmd_curate(curate_args)
        except Exception as exc:
            failures.append(f"{domain_id}: {type(exc).__name__}: {exc}")
    if failures:
        raise RuntimeError("weekly run incomplete: " + "; ".join(failures))
    return 0


def cmd_tree(args: argparse.Namespace) -> int:
    instance = load_instance(args.instance)
    domain = load_domain(instance, args.domain)
    conn = db.connect(instance.db_path)
    try:
        until = parse_time(args.until) if args.until else utc_now()
        snapshot_at = iso_utc(until)
        built_at = iso_utc(utc_now())
        _sync_domain_contract(conn, instance, domain, built_at)
        if args.backfill_weeks > 1:
            results = backfill_weekly_snapshots(
                conn,
                instance,
                domain,
                until=snapshot_at,
                weeks=args.backfill_weeks,
                built_at=built_at,
            )
        else:
            results = [
                build_domain_tree(
                    conn,
                    instance,
                    domain,
                    cutoff=snapshot_at,
                    built_at=built_at,
                )
            ]
        for result in results:
            sal = compute_domain_salience(
                conn,
                instance,
                domain,
                snapshot_at=result.snapshot_at,
                scored_at=built_at,
            )
            print(
                f"tree {result.domain_id} {result.snapshot_at}: "
                f"items={result.items} edges={result.edges} clusters={result.clusters} "
                f"leaves={result.leaves} primary={result.primary} secondary={result.secondary} "
                f"salience=({sal.landmarks}★/{sal.challengers}✦/{sal.endorsed}●/{sal.unverified}·)"
            )
        if args.report:
            since = until - timedelta(days=args.days)
            print()
            print(
                render_tree_report(
                    conn,
                    instance,
                    domain,
                    since=since,
                    until=until,
                    snapshot_at=snapshot_at,
                )
            )
        conn.commit()
        return 0
    finally:
        conn.close()


def cmd_salience(args: argparse.Namespace) -> int:
    instance = load_instance(args.instance)
    domain = load_domain(instance, args.domain)
    conn = db.connect(instance.db_path)
    try:
        if args.until:
            until = parse_time(args.until)
            snapshot_at = iso_utc(until)
        else:
            row = conn.execute(
                """
                SELECT MAX(snapshot_at) AS latest
                FROM tree_snapshots
                WHERE domain_id = ?
                """,
                (domain.domain_id,),
            ).fetchone()
            if row is None or not row["latest"]:
                raise RuntimeError(f"no tree snapshots found for domain {domain.domain_id}")
            snapshot_at = str(row["latest"])
            until = parse_time(snapshot_at)

        scored_at = iso_utc(utc_now())
        res = compute_domain_salience(
            conn,
            instance,
            domain,
            snapshot_at=snapshot_at,
            scored_at=scored_at,
        )
        conn.commit()
        print(
            f"salience {res.domain_id} {res.snapshot_at}: total={res.total} "
            f"landmarks={res.landmarks} challengers={res.challengers} "
            f"endorsed={res.endorsed} unverified={res.unverified}"
        )
        if args.report:
            since = until - timedelta(days=args.days)
            print()
            print(
                render_tree_report(
                    conn,
                    instance,
                    domain,
                    since=since,
                    until=until,
                    snapshot_at=snapshot_at,
                )
            )
        return 0
    finally:
        conn.close()


def _resolve_snapshot_at(
    conn: sqlite3.Connection,
    domain_id: str,
    until_arg: str | None,
) -> str:
    if until_arg:
        return iso_utc(parse_time(until_arg))
    row = conn.execute(
        """
        SELECT MAX(snapshot_at) AS latest
        FROM tree_snapshots
        WHERE domain_id = ?
        """,
        (domain_id,),
    ).fetchone()
    if row is None or not row["latest"]:
        raise RuntimeError(f"no tree snapshots found for domain {domain_id}")
    return str(row["latest"])


def _descendant_cluster_ids(
    conn: sqlite3.Connection,
    domain_id: str,
    snapshot_at: str,
    root_cid: str,
) -> list[str]:
    out: list[str] = []
    stack = [root_cid]
    seen: set[str] = set()
    while stack:
        cid = stack.pop()
        if cid in seen:
            continue
        seen.add(cid)
        out.append(cid)
        kids = [
            str(r["cluster_id"])
            for r in conn.execute(
                """
                SELECT cluster_id FROM tree_snapshots
                WHERE domain_id = ? AND snapshot_at = ? AND parent_cluster_id = ?
                """,
                (domain_id, snapshot_at, cid),
            ).fetchall()
        ]
        stack.extend(kids)
    return out


def _tag_cluster_curation(args: argparse.Namespace, *, tag_name: str, verb: str) -> int:
    instance = load_instance(args.instance)
    domain = load_domain(instance, args.domain)
    conn = db.connect(instance.db_path)
    try:
        snapshot_at = _resolve_snapshot_at(conn, domain.domain_id, args.until)
        now = iso_utc(utc_now())
        total_items = 0
        for cid in args.cluster_ids:
            if ":" in cid:
                exists = conn.execute(
                    """
                    SELECT 1 FROM domain_items
                    WHERE domain_id = ? AND item_id = ?
                    """,
                    (domain.domain_id, cid),
                ).fetchone()
                if exists is None:
                    raise ValueError(f"item {cid} not found in domain {domain.domain_id}")
                db.add_domain_tag(
                    conn,
                    domain.domain_id,
                    cid,
                    "curation",
                    tag_name,
                    f"item:{cid}",
                    now,
                )
                total_items += 1
                print(f"{verb} item {cid}")
                continue
            exists = conn.execute(
                """
                SELECT 1 FROM tree_snapshots
                WHERE domain_id = ? AND snapshot_at = ? AND cluster_id = ?
                """,
                (domain.domain_id, snapshot_at, cid),
            ).fetchone()
            if exists is None:
                raise ValueError(f"cluster {cid} not found in snapshot {snapshot_at}")

            kids = conn.execute(
                """
                SELECT cluster_id FROM tree_snapshots
                WHERE domain_id = ? AND snapshot_at = ? AND parent_cluster_id = ?
                """,
                (domain.domain_id, snapshot_at, cid),
            ).fetchall()
            if kids and not args.force:
                raise ValueError(
                    f"{cid} is not a leaf cluster ({len(kids)} children); "
                    "pass leaf cluster IDs or --force"
                )

            target_cids = _descendant_cluster_ids(conn, domain.domain_id, snapshot_at, cid)
            ph = ",".join("?" for _ in target_cids)
            item_rows = conn.execute(
                f"""
                SELECT DISTINCT item_id FROM tree_snapshot_members
                WHERE domain_id = ? AND snapshot_at = ? AND role = 'primary'
                  AND cluster_id IN ({ph})
                """,
                (domain.domain_id, snapshot_at, *target_cids),
            ).fetchall()
            source = f"cluster:{cid}@{snapshot_at[:10]}"
            for r in item_rows:
                db.add_domain_tag(
                    conn,
                    domain.domain_id,
                    str(r["item_id"]),
                    "curation",
                    tag_name,
                    source,
                    now,
                )
            total_items += len(item_rows)
            print(f"{verb} {cid} ({snapshot_at[:10]}): tagged {len(item_rows)} item(s) as {source}")
        conn.commit()
        print(f"total tagged: {total_items}")
        return 0
    finally:
        conn.close()


def _untag_cluster_curation(args: argparse.Namespace, *, tag_name: str, verb: str) -> int:
    instance = load_instance(args.instance)
    domain = load_domain(instance, args.domain)
    conn = db.connect(instance.db_path)
    try:
        try:
            snapshot_at: str | None = _resolve_snapshot_at(conn, domain.domain_id, args.until)
        except RuntimeError:
            snapshot_at = None
        removed = 0
        for cid in args.cluster_ids:
            if ":" in cid:
                cur = conn.execute(
                    """
                    DELETE FROM domain_item_tags
                    WHERE domain_id = ? AND namespace = 'curation' AND tag = ?
                      AND item_id = ?
                    """,
                    (domain.domain_id, tag_name, cid),
                )
                removed += cur.rowcount
                continue
            cur = conn.execute(
                """
                DELETE FROM domain_item_tags
                WHERE domain_id = ? AND namespace = 'curation' AND tag = ?
                  AND source LIKE ?
                """,
                (domain.domain_id, tag_name, f"cluster:{cid}@%"),
            )
            removed += cur.rowcount
            if snapshot_at is not None:
                target_cids = _descendant_cluster_ids(conn, domain.domain_id, snapshot_at, cid)
                ph_c = ",".join("?" for _ in target_cids)
                member_ids = [
                    str(r["item_id"])
                    for r in conn.execute(
                        f"""
                        SELECT DISTINCT item_id FROM tree_snapshot_members
                        WHERE domain_id = ? AND snapshot_at = ? AND role = 'primary'
                          AND cluster_id IN ({ph_c})
                        """,
                        (domain.domain_id, snapshot_at, *target_cids),
                    ).fetchall()
                ]
                if member_ids:
                    for start in range(0, len(member_ids), 500):
                        chunk = member_ids[start : start + 500]
                        ph_i = ",".join("?" for _ in chunk)
                        cur2 = conn.execute(
                            f"""
                            DELETE FROM domain_item_tags
                            WHERE domain_id = ? AND namespace = 'curation' AND tag = ?
                              AND item_id IN ({ph_i})
                            """,
                            (domain.domain_id, tag_name, *chunk),
                        )
                        removed += cur2.rowcount
        conn.commit()
        print(f"{verb} {', '.join(args.cluster_ids)}: removed {removed} tag row(s)")
        return 0
    finally:
        conn.close()


def _list_cluster_curation(args: argparse.Namespace, *, tag_name: str) -> int:
    instance = load_instance(args.instance)
    domain = load_domain(instance, args.domain)
    conn = db.connect(instance.db_path)
    try:
        rows = conn.execute(
            """
            SELECT source, COUNT(DISTINCT item_id) AS cnt
            FROM domain_item_tags
            WHERE domain_id = ? AND namespace = 'curation' AND tag = ?
            GROUP BY source
            ORDER BY source ASC
            """,
            (domain.domain_id, tag_name),
        ).fetchall()
        if not rows:
            print(f"no {tag_name} clusters in {domain.domain_id}")
            return 0
        total_distinct = conn.execute(
            """
            SELECT COUNT(DISTINCT item_id) AS cnt
            FROM domain_item_tags
            WHERE domain_id = ? AND namespace = 'curation' AND tag = ?
            """,
            (domain.domain_id, tag_name),
        ).fetchone()["cnt"]
        for row in rows:
            print(f"{row['source']}  items={row['cnt']}")
        print(f"total distinct {tag_name} items: {total_distinct}")
        return 0
    finally:
        conn.close()


def cmd_ignore(args: argparse.Namespace) -> int:
    return _tag_cluster_curation(args, tag_name="ignored", verb="ignored")


def cmd_unignore(args: argparse.Namespace) -> int:
    return _untag_cluster_curation(args, tag_name="ignored", verb="unignored")


def cmd_ignored(args: argparse.Namespace) -> int:
    return _list_cluster_curation(args, tag_name="ignored")


def cmd_pin(args: argparse.Namespace) -> int:
    return _tag_cluster_curation(args, tag_name="pinned", verb="pinned")


def cmd_unpin(args: argparse.Namespace) -> int:
    return _untag_cluster_curation(args, tag_name="pinned", verb="unpinned")


def cmd_pinned(args: argparse.Namespace) -> int:
    return _list_cluster_curation(args, tag_name="pinned")


def _fts_query(text: str) -> str:
    tokens = re.findall(r"[\w.-]+", text, flags=re.UNICODE)
    if not tokens:
        raise ValueError("search query has no searchable tokens")
    return " AND ".join(f'"{token.replace(chr(34), chr(34) * 2)}"' for token in tokens)


def cmd_search(args: argparse.Namespace) -> int:
    instance = load_instance(args.instance)
    conn = db.connect(instance.db_path)
    try:
        event_field = instance.event_time_field
        params: list[str | int] = []
        domain_join = ""
        if args.domain:
            load_domain(instance, args.domain)
            domain_join = "JOIN domain_items di ON di.item_id = i.item_id AND di.domain_id = ?"
            params.append(args.domain)
        params.append(_fts_query(args.query))
        params.append(args.limit)
        rows = conn.execute(
            f"""
            SELECT i.item_id, i.headline, i.{event_field} AS event_at, i.canonical_url,
                   snippet(items_fts, 2, '⟦', '⟧', ' … ', 28) AS snippet
            FROM items_fts
            JOIN items i ON i.item_id = items_fts.item_id
            {domain_join}
            WHERE items_fts MATCH ?
            ORDER BY bm25(items_fts), i.{event_field} DESC
            LIMIT ?
            """,
            tuple(params),
        ).fetchall()
        for row in rows:
            print(f"{row['item_id']}  {row['event_at'][:10]}  {row['headline']}")
            print(f"  {row['snippet']}")
            print(f"  {row['canonical_url']}")
        print(f"{len(rows)} result(s)")
        return 0
    finally:
        conn.close()


def _load_taste_text(domain: DomainConfig) -> str:
    taste_path = domain.root / "taste.md"
    if taste_path.is_file():
        return taste_path.read_text(encoding="utf-8")
    return ""


def _build_ref_maps(rows: list[sqlite3.Row]) -> tuple[dict[str, str], dict[str, str]]:
    ref_to_item: dict[str, str] = {}
    arxiv_to_item: dict[str, str] = {}
    for row in rows:
        iid = str(row["item_id"])
        ref_to_item[iid] = iid
        if iid.startswith("arxiv:"):
            arxiv_to_item[iid.split(":", 1)[1]] = iid
        if iid.startswith("lesswrong:"):
            ref_to_item.setdefault(f"lw:{iid.split(':', 1)[1]}", iid)
        try:
            meta = json.loads(row["metadata_json"] or "{}")
        except ValueError:
            meta = {}
        if isinstance(meta, dict):
            if meta.get("arxiv_id"):
                arxiv_to_item.setdefault(str(meta["arxiv_id"]), iid)
            if meta.get("openalex_id"):
                oa = str(meta["openalex_id"])
                ref_to_item.setdefault(f"openalex:{oa}", iid)
                ref_to_item.setdefault(f"oa:{oa}", iid)
    return ref_to_item, arxiv_to_item


def _resolve_dst(
    dst_ref: str, ref_to_item: dict[str, str], arxiv_to_item: dict[str, str]
) -> str | None:
    hit = ref_to_item.get(dst_ref)
    if hit is not None:
        return hit
    if dst_ref.startswith("arxiv:"):
        return arxiv_to_item.get(dst_ref.split(":", 1)[1])
    return None


def _row_to_editorial_item(
    row: sqlite3.Row,
    *,
    event_field: str,
    sal_row: sqlite3.Row | None = None,
) -> dict[str, object]:
    features_raw = sal_row["features_json"] if sal_row is not None else None
    return {
        "item_id": str(row["item_id"]),
        "kind": str(row["kind"]),
        "headline": str(row["headline"]),
        "content": str(row["content"] or ""),
        "tldr": str(row["tldr"] or ""),
        "canonical_url": str(row["canonical_url"] or ""),
        "event_ts": str(row[event_field] or ""),
        "badge": format_item_badge(str(row["kind"]), row["endorsement_json"], features_raw),
    }


def cmd_scan(args: argparse.Namespace) -> int:
    instance = load_instance(args.instance)
    domain = load_domain(instance, args.domain)
    conn = db.connect(instance.db_path)
    try:
        snapshot_at = _resolve_snapshot_at(conn, domain.domain_id, args.until)
        target_cids: list[str] = []
        seen_cids: set[str] = set()
        for cid in args.cluster_ids:
            exists = conn.execute(
                """
                SELECT 1 FROM tree_snapshots
                WHERE domain_id = ? AND snapshot_at = ? AND cluster_id = ?
                """,
                (domain.domain_id, snapshot_at, cid),
            ).fetchone()
            if exists is None:
                raise ValueError(f"cluster {cid} not found in snapshot {snapshot_at}")
            for desc in _descendant_cluster_ids(conn, domain.domain_id, snapshot_at, cid):
                if desc not in seen_cids:
                    seen_cids.add(desc)
                    target_cids.append(desc)

        ph_c = ",".join("?" for _ in target_cids)
        in_branch_ids = {
            str(r["item_id"])
            for r in conn.execute(
                f"""
                SELECT DISTINCT item_id FROM tree_snapshot_members
                WHERE domain_id = ? AND snapshot_at = ? AND role = 'primary'
                  AND cluster_id IN ({ph_c})
                """,
                (domain.domain_id, snapshot_at, *target_cids),
            ).fetchall()
        }

        event_field = instance.event_time_field
        all_rows = conn.execute(
            f"""
            SELECT i.item_id, i.kind, i.headline, i.content, i.tldr, i.canonical_url,
                   i.{event_field}, i.endorsement_json, i.metadata_json
            FROM domain_items di
            JOIN items i ON i.item_id = di.item_id
            WHERE di.domain_id = ? AND di.status != 'excluded'
            ORDER BY i.{event_field} DESC, i.item_id ASC
            """,
            (domain.domain_id,),
        ).fetchall()
        row_by_id = {str(r["item_id"]): r for r in all_rows}

        sal_by_id = {
            str(r["item_id"]): r
            for r in conn.execute(
                """
                SELECT item_id, role, landmark_score, challenger_score, features_json
                FROM item_salience
                WHERE domain_id = ? AND snapshot_at = ?
                """,
                (domain.domain_id, snapshot_at),
            ).fetchall()
        }

        ref_to_item, arxiv_to_item = _build_ref_maps(all_rows)
        neighbor_ids: set[str] = set()
        if in_branch_ids:
            branch_list = sorted(in_branch_ids)
            for start in range(0, len(branch_list), 500):
                chunk = branch_list[start : start + 500]
                ph = ",".join("?" for _ in chunk)
                for lk in conn.execute(
                    f"SELECT src_item_id, dst_ref FROM item_links WHERE src_item_id IN ({ph})",
                    chunk,
                ).fetchall():
                    dst = _resolve_dst(str(lk["dst_ref"]), ref_to_item, arxiv_to_item)
                    if dst and dst in row_by_id and dst not in in_branch_ids:
                        neighbor_ids.add(dst)

            # Also include incoming citations from domain items to in_branch_ids.
            all_ids = list(row_by_id)
            for start in range(0, len(all_ids), 500):
                chunk = all_ids[start : start + 500]
                ph = ",".join("?" for _ in chunk)
                for lk in conn.execute(
                    f"SELECT src_item_id, dst_ref FROM item_links WHERE src_item_id IN ({ph})",
                    chunk,
                ).fetchall():
                    src = str(lk["src_item_id"])
                    if src in in_branch_ids:
                        continue
                    dst = _resolve_dst(str(lk["dst_ref"]), ref_to_item, arxiv_to_item)
                    if dst and dst in in_branch_ids and src in row_by_id:
                        neighbor_ids.add(src)

        # SPECTER2 cross-branch semantic salvage via centered cosine centroid.
        salvage_ids: list[str] = []
        if args.top_k > 0 and in_branch_ids:
            emb_rows = conn.execute(
                """
                SELECT e.item_id, e.vector_json
                FROM item_embeddings e
                JOIN domain_items di ON di.item_id = e.item_id AND di.domain_id = ?
                WHERE e.model = ? AND di.status != 'excluded'
                """,
                (domain.domain_id, instance.embedding_model),
            ).fetchall()
            if len(emb_rows) >= 2:
                emb_ids = [str(r["item_id"]) for r in emb_rows]
                mat = np.asarray(
                    [json.loads(r["vector_json"]) for r in emb_rows],
                    dtype=np.float32,
                )
                mat = mat - mat.mean(axis=0, keepdims=True)
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                mat = mat / np.clip(norms, 1e-12, None)
                branch_idxs = [idx for idx, iid in enumerate(emb_ids) if iid in in_branch_ids]
                if branch_idxs:
                    centroid = mat[branch_idxs].mean(axis=0)
                    cnorm = float(np.linalg.norm(centroid))
                    if cnorm > 1e-12:
                        centroid = centroid / cnorm
                        sims = mat @ centroid
                        excluded = in_branch_ids | neighbor_ids
                        scored = [
                            (float(sims[idx]), emb_ids[idx])
                            for idx in range(len(emb_ids))
                            if emb_ids[idx] not in excluded and float(sims[idx]) > 0.0
                        ]
                        scored.sort(key=lambda pair: (-pair[0], pair[1]))
                        salvage_ids = [iid for _, iid in scored[: args.top_k]]

        in_branch_items = [
            _row_to_editorial_item(row_by_id[iid], event_field=event_field, sal_row=sal_by_id.get(iid))
            for iid in row_by_id
            if iid in in_branch_ids
        ]
        neighbor_items = [
            _row_to_editorial_item(row_by_id[iid], event_field=event_field, sal_row=sal_by_id.get(iid))
            for iid in row_by_id
            if iid in neighbor_ids
        ]
        salvage_items = [
            _row_to_editorial_item(row_by_id[iid], event_field=event_field, sal_row=sal_by_id.get(iid))
            for iid in salvage_ids
            if iid in row_by_id
        ]

        text = render_scan_pack(
            domain_id=domain.domain_id,
            snapshot_at=snapshot_at,
            cluster_ids=args.cluster_ids,
            taste_text=_load_taste_text(domain),
            in_branch=in_branch_items,
            citation_neighbors=neighbor_items,
            semantic_salvage=salvage_items,
            noted_ids=existing_note_ids(instance),
        )
        out_path = args.out or (
            instance.root / "workbench" / domain.domain_id / f"scan-{snapshot_at[:10]}.md"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        approx_tokens = max(1, len(text) // 4)
        print(
            f"scan {domain.domain_id} ({snapshot_at[:10]}): "
            f"in_branch={len(in_branch_items)} neighbors={len(neighbor_items)} "
            f"salvage={len(salvage_items)} total={len(in_branch_items) + len(neighbor_items) + len(salvage_items)} "
            f"chars={len(text)} (~{approx_tokens} tok) -> {out_path}"
        )
        return 0
    finally:
        conn.close()


def cmd_inspect(args: argparse.Namespace) -> int:
    instance = load_instance(args.instance)
    domain = load_domain(instance, args.domain)
    conn = db.connect(instance.db_path)
    try:
        try:
            snapshot_at = _resolve_snapshot_at(conn, domain.domain_id, args.until)
        except RuntimeError:
            snapshot_at = iso_utc(utc_now())

        event_field = instance.event_time_field
        all_rows = conn.execute(
            f"""
            SELECT i.item_id, i.kind, i.headline, i.content, i.tldr, i.canonical_url,
                   i.{event_field}, i.endorsement_json, i.metadata_json
            FROM domain_items di
            JOIN items i ON i.item_id = di.item_id
            WHERE di.domain_id = ? AND di.status != 'excluded'
            """,
            (domain.domain_id,),
        ).fetchall()
        row_by_id = {str(r["item_id"]): r for r in all_rows}
        requested = list(dict.fromkeys(args.item_ids))
        missing = [iid for iid in requested if iid not in row_by_id]
        if missing:
            raise ValueError(f"item(s) not found in domain {domain.domain_id}: {', '.join(missing)}")

        sal_by_id = {
            str(r["item_id"]): r
            for r in conn.execute(
                """
                SELECT item_id, role, landmark_score, challenger_score, features_json
                FROM item_salience
                WHERE domain_id = ? AND snapshot_at = ?
                """,
                (domain.domain_id, snapshot_at),
            ).fetchall()
        }
        landmark_ids = {
            iid for iid, sr in sal_by_id.items() if str(sr["role"]) == "landmark"
        }
        pool_set = set(requested)
        relevant_targets = pool_set | landmark_ids
        ref_to_item, arxiv_to_item = _build_ref_maps(all_rows)

        citations: dict[str, dict[str, list[str]]] = {
            iid: {"cites": [], "cited_by": []} for iid in requested
        }
        all_ids = list(row_by_id)
        for start in range(0, len(all_ids), 500):
            chunk = all_ids[start : start + 500]
            ph = ",".join("?" for _ in chunk)
            for lk in conn.execute(
                f"SELECT src_item_id, dst_ref FROM item_links WHERE src_item_id IN ({ph})",
                chunk,
            ).fetchall():
                src = str(lk["src_item_id"])
                dst = _resolve_dst(str(lk["dst_ref"]), ref_to_item, arxiv_to_item)
                if not dst or dst == src or dst not in row_by_id:
                    continue
                if src in pool_set and dst in relevant_targets:
                    label = f"{dst} ({row_by_id[dst]['headline'][:60]})"
                    if label not in citations[src]["cites"]:
                        citations[src]["cites"].append(label)
                if dst in pool_set and src in pool_set:
                    label = f"{src} ({row_by_id[src]['headline'][:60]})"
                    if label not in citations[dst]["cited_by"]:
                        citations[dst]["cited_by"].append(label)

        external_critiques: dict[str, dict[str, object]] = {}
        items_out: list[dict[str, object]] = []
        for iid in requested:
            row = row_by_id[iid]
            items_out.append(
                _row_to_editorial_item(row, event_field=event_field, sal_row=sal_by_id.get(iid))
            )
            if args.no_external:
                continue
            lw_comments = []
            or_reviews = []
            if iid.startswith("lesswrong:"):
                lw_comments = external_source.fetch_lesswrong_comments(
                    iid, user_agent=instance.user_agent
                )
            else:
                or_reviews = external_source.fetch_openreview_weaknesses(
                    str(row["headline"]), user_agent=instance.user_agent
                )
            external_critiques[iid] = {
                "lw_comments": lw_comments,
                "openreview": or_reviews,
            }

        text = render_inspect_pack(
            domain_id=domain.domain_id,
            snapshot_at=snapshot_at,
            taste_text=_load_taste_text(domain),
            items=items_out,
            citations=citations,
            external_critiques=external_critiques,
            noted_ids=existing_note_ids(instance),
        )
        out_path = args.out or (
            instance.root / "workbench" / domain.domain_id / f"inspect-{snapshot_at[:10]}.md"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        lw_hits = sum(1 for v in external_critiques.values() if v.get("lw_comments"))
        or_hits = sum(1 for v in external_critiques.values() if v.get("openreview"))
        print(
            f"inspect {domain.domain_id}: items={len(items_out)} "
            f"lw_hits={lw_hits} openreview_hits={or_hits} chars={len(text)} -> {out_path}"
        )
        return 0
    finally:
        conn.close()


def cmd_pack_read(args: argparse.Namespace) -> int:
    instance = load_instance(args.instance)
    domain = load_domain(instance, args.domain)
    conn = db.connect(instance.db_path)
    try:
        noted_ids = existing_note_ids(instance)
        out_dir = args.out_dir or (instance.root / "workbench" / domain.domain_id / "read-pack")
        out_dir.mkdir(parents=True, exist_ok=True)
        requested = list(dict.fromkeys(args.item_ids))
        written = 0
        skipped = 0
        for iid in requested:
            if iid in noted_ids and not args.force:
                print(f"[skip] {iid} -> already noted at {note_path_for(instance, iid)}")
                skipped += 1
                continue
            row = conn.execute(
                """
                SELECT item_id, kind, headline, content, canonical_url, published_at, metadata_json
                FROM items WHERE item_id = ?
                """,
                (iid,),
            ).fetchone()
            if row is None:
                raise ValueError(f"item not found: {iid}")
            try:
                meta = json.loads(row["metadata_json"] or "{}")
            except ValueError:
                meta = {}
            item_dict = {
                "item_id": str(row["item_id"]),
                "kind": str(row["kind"]),
                "headline": str(row["headline"]),
                "content": str(row["content"] or ""),
                "canonical_url": str(row["canonical_url"] or ""),
                "metadata": meta if isinstance(meta, dict) else {},
            }
            payload = external_source.fetch_clean_fulltext(
                item_dict, user_agent=instance.user_agent
            )
            prompt_md = render_read_card_prompt(item_dict, payload)
            dest = out_dir / safe_item_filename(iid)
            dest.write_text(prompt_md, encoding="utf-8")
            written += 1
            print(
                f"[{payload['status']}] {iid} source={payload['source']} "
                f"chars={len(payload['text'])} -> {dest}"
            )
        print(f"pack-read {domain.domain_id}: written={written} skipped={skipped} dir={out_dir}")
        return 0
    finally:
        conn.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="observatory")
    sub = parser.add_subparsers(dest="command", required=True)

    init_parser = sub.add_parser("init", help="Initialize one observation instance database.")
    init_parser.add_argument("instance", type=Path)
    init_parser.set_defaults(func=cmd_init)

    migrate_parser = sub.add_parser("migrate", help="Explicitly migrate one instance database.")
    migrate_parser.add_argument("instance", type=Path)
    migrate_parser.set_defaults(func=cmd_migrate)

    fetch_parser = sub.add_parser("fetch", help="Fetch candidates for one configured domain.")
    fetch_parser.add_argument("instance", type=Path)
    fetch_parser.add_argument("domain")
    fetch_parser.add_argument("--since")
    fetch_parser.add_argument("--until")
    fetch_parser.add_argument("--max-results", type=int)
    fetch_parser.add_argument("--dry-run", action="store_true")
    fetch_parser.add_argument("--resolve-passive", action="store_true")
    fetch_parser.add_argument("--enrich-s2", action="store_true")
    fetch_parser.set_defaults(func=cmd_fetch)

    enrich_parser = sub.add_parser("enrich", help="Enrich domain items with Semantic Scholar TL;DRs.")
    enrich_parser.add_argument("instance", type=Path)
    enrich_parser.add_argument("domain")
    enrich_parser.add_argument("--batch-size", type=int, default=200)
    enrich_parser.add_argument("--limit", type=int)
    enrich_parser.add_argument("--force", action="store_true")
    enrich_parser.set_defaults(func=cmd_enrich)

    retag_parser = sub.add_parser("retag", help="Reapply one domain taxonomy.")
    retag_parser.add_argument("instance", type=Path)
    retag_parser.add_argument("domain")
    retag_parser.set_defaults(func=cmd_retag)

    workbench_parser = sub.add_parser(
        "workbench", help="Build deterministic model-only material for weekly curation."
    )
    workbench_parser.add_argument("instance", type=Path)
    workbench_parser.add_argument("domain")
    workbench_parser.add_argument("--days", type=int, default=7)
    workbench_parser.add_argument("--since")
    workbench_parser.add_argument("--until")
    workbench_parser.add_argument("--write", action="store_true")
    workbench_parser.set_defaults(func=cmd_workbench)

    curate_parser = sub.add_parser(
        "curate", help="Build tree/workbench, run the configured curator, validate, and atomically publish."
    )
    curate_parser.add_argument("instance", type=Path)
    curate_parser.add_argument("domain")
    curate_parser.add_argument("--days", type=int, default=7)
    curate_parser.add_argument("--since")
    curate_parser.add_argument("--until")
    curate_parser.set_defaults(func=cmd_curate)

    weekly_parser = sub.add_parser(
        "weekly", help="Run the complete reusable pipeline: fetch then curate each selected domain."
    )
    weekly_parser.add_argument("instance", type=Path)
    weekly_parser.add_argument("--domain", action="append")
    weekly_parser.add_argument("--days", type=int, default=7)
    weekly_parser.add_argument("--since")
    weekly_parser.add_argument("--until")
    weekly_parser.add_argument("--max-results", type=int)
    weekly_parser.set_defaults(func=cmd_weekly)

    tree_parser = sub.add_parser(
        "tree", help="Build a domain Leiden tree, persist a weekly snapshot, and optionally report changes."
    )
    tree_parser.add_argument("instance", type=Path)
    tree_parser.add_argument("domain")
    tree_parser.add_argument("--until")
    tree_parser.add_argument("--backfill-weeks", type=int, default=1)
    tree_parser.add_argument("--report", action="store_true")
    tree_parser.add_argument("--days", type=int, default=7)
    tree_parser.set_defaults(func=cmd_tree)

    salience_parser = sub.add_parser(
        "salience", help="Compute deterministic Layer 2A salience scores for a tree snapshot."
    )
    salience_parser.add_argument("instance", type=Path)
    salience_parser.add_argument("domain")
    salience_parser.add_argument("--until")
    salience_parser.add_argument("--report", action="store_true")
    salience_parser.add_argument("--days", type=int, default=7)
    salience_parser.set_defaults(func=cmd_salience)

    ignore_parser = sub.add_parser(
        "ignore", help="Tag leaf cluster members as ignored for soft attenuation and folding."
    )
    ignore_parser.add_argument("instance", type=Path)
    ignore_parser.add_argument("domain")
    ignore_parser.add_argument("cluster_ids", nargs="+")
    ignore_parser.add_argument("--until")
    ignore_parser.add_argument("--force", action="store_true")
    ignore_parser.set_defaults(func=cmd_ignore)

    unignore_parser = sub.add_parser(
        "unignore", help="Remove ignored tags for one or more clusters."
    )
    unignore_parser.add_argument("instance", type=Path)
    unignore_parser.add_argument("domain")
    unignore_parser.add_argument("cluster_ids", nargs="+")
    unignore_parser.add_argument("--until")
    unignore_parser.set_defaults(func=cmd_unignore)

    ignored_parser = sub.add_parser(
        "ignored", help="List ignored cluster tag sources and item counts."
    )
    ignored_parser.add_argument("instance", type=Path)
    ignored_parser.add_argument("domain")
    ignored_parser.set_defaults(func=cmd_ignored)

    pin_parser = sub.add_parser(
        "pin", help="Pin leaf cluster members so they stay highlighted across rebuilds."
    )
    pin_parser.add_argument("instance", type=Path)
    pin_parser.add_argument("domain")
    pin_parser.add_argument("cluster_ids", nargs="+")
    pin_parser.add_argument("--until")
    pin_parser.add_argument("--force", action="store_true")
    pin_parser.set_defaults(func=cmd_pin)

    unpin_parser = sub.add_parser(
        "unpin", help="Remove pinned tags for one or more clusters."
    )
    unpin_parser.add_argument("instance", type=Path)
    unpin_parser.add_argument("domain")
    unpin_parser.add_argument("cluster_ids", nargs="+")
    unpin_parser.add_argument("--until")
    unpin_parser.set_defaults(func=cmd_unpin)

    pinned_parser = sub.add_parser(
        "pinned", help="List pinned cluster tag sources and item counts."
    )
    pinned_parser.add_argument("instance", type=Path)
    pinned_parser.add_argument("domain")
    pinned_parser.set_defaults(func=cmd_pinned)

    search_parser = sub.add_parser("search", help="Search shared item headlines and content with FTS5.")
    search_parser.add_argument("instance", type=Path)
    search_parser.add_argument("query")
    search_parser.add_argument("--domain")
    search_parser.add_argument("--limit", type=int, default=10)
    search_parser.set_defaults(func=cmd_search)

    scan_parser = sub.add_parser(
        "scan", help="Export 2A wide-recall scan pack (in-branch + citation neighbors + SPECTER2 salvage)."
    )
    scan_parser.add_argument("instance", type=Path)
    scan_parser.add_argument("domain")
    scan_parser.add_argument("cluster_ids", nargs="+")
    scan_parser.add_argument("--top-k", type=int, default=15)
    scan_parser.add_argument("--until")
    scan_parser.add_argument("--out", type=Path)
    scan_parser.set_defaults(func=cmd_scan)

    inspect_parser = sub.add_parser(
        "inspect", help="Export 2B precision triage pack with citations and LW/OpenReview critiques."
    )
    inspect_parser.add_argument("instance", type=Path)
    inspect_parser.add_argument("domain")
    inspect_parser.add_argument("item_ids", nargs="+")
    inspect_parser.add_argument("--no-external", action="store_true")
    inspect_parser.add_argument("--until")
    inspect_parser.add_argument("--out", type=Path)
    inspect_parser.set_defaults(func=cmd_inspect)

    pack_read_parser = sub.add_parser(
        "pack-read", help="Fetch clean fulltexts and export Hydrogen deep-reading card tasks."
    )
    pack_read_parser.add_argument("instance", type=Path)
    pack_read_parser.add_argument("domain")
    pack_read_parser.add_argument("item_ids", nargs="+")
    pack_read_parser.add_argument("--force", action="store_true")
    pack_read_parser.add_argument("--out-dir", type=Path)
    pack_read_parser.set_defaults(func=cmd_pack_read)
    return parser


def main(argv: list[str] | None = None) -> int:
    load_env_file(PROJECT_ROOT / ".env")
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        print(f"observatory: {exc}", file=sys.stderr)
        return 2
