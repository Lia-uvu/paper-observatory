from __future__ import annotations

import json
import os
import sqlite3
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any

from .. import db


BATCH_URL = "https://api.semanticscholar.org/graph/v1/paper/batch?fields=tldr,externalIds"


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _lookup_key(metadata_json: str, item_id: str) -> str | None:
    try:
        meta = json.loads(metadata_json or "{}")
    except ValueError:
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    arxiv_id = str(meta.get("arxiv_id") or "").strip()
    if arxiv_id:
        return f"ARXIV:{arxiv_id}"
    if item_id.startswith("arxiv:"):
        return f"ARXIV:{item_id.split(':', 1)[1]}"
    doi = str(meta.get("doi") or "").strip()
    if doi:
        return f"DOI:{doi}"
    return None


def _post_batch(
    ids: list[str],
    *,
    user_agent: str,
    api_key: str = "",
    timeout: float = 45.0,
) -> list[dict[str, Any] | None]:
    headers = {
        "User-Agent": user_agent,
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    if api_key:
        headers["x-api-key"] = api_key
    data = json.dumps({"ids": ids}).encode("utf-8")
    for attempt in range(4):
        req = urllib.request.Request(BATCH_URL, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            if exc.code in {429, 500, 502, 503, 504} and attempt < 3:
                time.sleep(3.0 * (2**attempt))
                continue
            raise RuntimeError(f"Semantic Scholar HTTP {exc.code}: {body}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < 3:
                time.sleep(3.0 * (2**attempt))
                continue
            raise RuntimeError(f"Semantic Scholar request failed: {exc}") from exc
    raise AssertionError("unreachable")


def enrich_domain_tldrs(
    conn: sqlite3.Connection,
    domain_id: str,
    *,
    user_agent: str,
    batch_size: int = 200,
    max_items: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Fetch available Semantic Scholar TL;DRs for papers in `domain_id`.

    Leaves missing TL;DRs blank (no LLM fallback). Commits after each batch so
    partial progress survives rate limits.
    """
    rows = conn.execute(
        """
        SELECT i.item_id, i.tldr, i.metadata_json
        FROM domain_items di
        JOIN items i ON i.item_id = di.item_id
        WHERE di.domain_id = ? AND di.status != 'excluded' AND i.kind = 'paper'
        ORDER BY i.published_at DESC, i.item_id ASC
        """,
        (domain_id,),
    ).fetchall()

    candidates: list[tuple[str, str]] = []
    skipped_no_key = 0
    for row in rows:
        if not force and str(row["tldr"] or "").strip():
            continue
        try:
            meta = json.loads(row["metadata_json"] or "{}")
        except ValueError:
            meta = {}
        if not force and isinstance(meta, dict) and meta.get("s2_checked_at"):
            continue
        key = _lookup_key(str(row["metadata_json"] or "{}"), str(row["item_id"]))
        if not key:
            skipped_no_key += 1
            continue
        candidates.append((str(row["item_id"]), key))
        if max_items is not None and len(candidates) >= max_items:
            break

    api_key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "").strip()
    checked = 0
    filled = 0
    missing = 0
    error_message = ""

    for start in range(0, len(candidates), batch_size):
        batch = candidates[start : start + batch_size]
        lookup_ids = [key for _item_id, key in batch]
        try:
            results = _post_batch(lookup_ids, user_agent=user_agent, api_key=api_key)
        except RuntimeError as exc:
            error_message = str(exc)
            break

        now = _utc_now()
        for (item_id, _key), entry in zip(batch, results, strict=False):
            checked += 1
            tldr_text = ""
            if isinstance(entry, dict):
                tldr_obj = entry.get("tldr")
                if isinstance(tldr_obj, dict):
                    tldr_text = " ".join(str(tldr_obj.get("text") or "").split())
            if tldr_text:
                filled += 1
            else:
                missing += 1
            db.update_item_tldr(conn, item_id, tldr_text, now)
        conn.commit()
        if start + batch_size < len(candidates):
            time.sleep(1.1)

    return {
        "candidates": len(candidates),
        "skipped_no_key": skipped_no_key,
        "checked": checked,
        "filled": filled,
        "missing": missing,
        "error": error_message,
    }
