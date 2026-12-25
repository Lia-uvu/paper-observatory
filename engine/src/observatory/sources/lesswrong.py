from __future__ import annotations

import html as html_lib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any

from ..models import Author, FetchResult, ItemLink, NormalizedItem
from .openalex import ARXIV_RE, extract_code_urls


GQL_URL = "https://www.lesswrong.com/graphql"

LW_AF_POST_RE = re.compile(
    r"(?:lesswrong\.com|alignmentforum\.org)/posts/([A-Za-z0-9]+)", re.I
)
ZENODO_URL_RE = re.compile(r"(?:10\.5281/zenodo\.(\d+)|zenodo\.org/records?/(\d+))", re.I)
HREF_RE = re.compile(r'href=["\'](https?://[^"\'\s<>]+)["\']', re.I)


def _http_gql(query: str, variables: dict[str, Any], *, user_agent: str) -> dict[str, Any]:
    headers = {
        "User-Agent": user_agent,
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    data = json.dumps({"query": query, "variables": variables}).encode("utf-8")
    req = urllib.request.Request(GQL_URL, data=data, headers=headers, method="POST")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=45.0) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if payload.get("errors"):
                raise RuntimeError(f"LessWrong GraphQL error: {payload['errors']}")
            return payload
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            if exc.code in {429, 500, 502, 503, 504} and attempt < 3:
                time.sleep(1.5 * (2**attempt))
                continue
            raise RuntimeError(f"LessWrong HTTP {exc.code}: {body}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < 3:
                time.sleep(1.5 * (2**attempt))
                continue
            raise RuntimeError(f"LessWrong request failed: {exc}") from exc
    raise AssertionError("unreachable")


def normalize_outbound_target(raw_url: str) -> str | None:
    u = html_lib.unescape(raw_url).strip()
    m_ax = ARXIV_RE.search(u)
    if m_ax:
        return f"arxiv:{m_ax.group(1)}"
    m_lw = LW_AF_POST_RE.search(u)
    if m_lw:
        return f"lesswrong:{m_lw.group(1)}"
    m_zen = ZENODO_URL_RE.search(u)
    if m_zen:
        zid = m_zen.group(1) or m_zen.group(2)
        return f"zenodo:{zid}"
    parsed = urllib.parse.urlparse(u)
    host = (parsed.netloc or "").lower().removeprefix("www.")
    if "transformer-circuits.pub" in host:
        path = parsed.path.rstrip("/") or "/"
        return f"url:https://transformer-circuits.pub{path}"
    return None


def _iso_utc(raw_ts: str | None) -> str:
    text = (raw_ts or "").strip()
    if not text:
        return ""
    if len(text) == 10:
        return f"{text}T00:00:00Z"
    return text[:19] + "Z" if "T" in text else f"{text[:10]}T00:00:00Z"


def fetch_query(
    search_query: str,
    *,
    since: datetime,
    until: datetime,
    max_results: int,
    user_agent: str,
    kind: str = "blog",
) -> FetchResult:
    """Fetch LessWrong posts tagged with `search_query` (slug) in [since, until]."""
    tag_slug = search_query.strip()
    tag_query = """
    query GetTag($slug: String) {
      tags(selector: { tagBySlug: { slug: $slug } }) {
        results { _id name slug }
      }
    }
    """
    tag_res = _http_gql(tag_query, {"slug": tag_slug}, user_agent=user_agent)
    tag_results = ((tag_res.get("data") or {}).get("tags") or {}).get("results") or []
    if not tag_results or not tag_results[0].get("_id"):
        raise RuntimeError(f"Could not find LessWrong tag slug={tag_slug!r}")
    tag_id = str(tag_results[0]["_id"])

    tagrels_query = """
    query TagPosts($tagId: String, $limit: Int, $offset: Int) {
      tagRels(selector: { postsWithTag: { tagId: $tagId } }, limit: $limit, offset: $offset) {
        results {
          post {
            _id
            title
            slug
            postedAt
            baseScore
            commentCount
            url
            user { displayName }
          }
        }
      }
    }
    """

    since_date = since.astimezone(timezone.utc).strftime("%Y-%m-%d")
    until_date = until.astimezone(timezone.utc).strftime("%Y-%m-%d")

    meta_by_id: dict[str, dict[str, Any]] = {}
    offset = 0
    page_limit = 200
    while offset < 3000:
        res = _http_gql(
            tagrels_query,
            {"tagId": tag_id, "limit": page_limit, "offset": offset},
            user_agent=user_agent,
        )
        results = ((res.get("data") or {}).get("tagRels") or {}).get("results") or []
        if not results:
            break
        for tr in results:
            p = tr.get("post") or {}
            pid = p.get("_id")
            posted = str(p.get("postedAt") or "")[:10]
            if pid and since_date <= posted <= until_date:
                meta_by_id[str(pid)] = p
        if len(results) < page_limit:
            break
        offset += page_limit
        time.sleep(0.15)

    all_pids = sorted(meta_by_id)[:max_results]
    contents_query = """
    query PostContents($postIds: [String!], $limit: Int) {
      posts(selector: { default: { postIds: $postIds } }, limit: $limit) {
        results {
          _id
          contents {
            plaintextMainText
            html
          }
        }
      }
    }
    """
    contents_by_id: dict[str, dict[str, Any]] = {}
    for start in range(0, len(all_pids), 50):
        batch = all_pids[start : start + 50]
        res = _http_gql(
            contents_query,
            {"postIds": batch, "limit": len(batch)},
            user_agent=user_agent,
        )
        for item in ((res.get("data") or {}).get("posts") or {}).get("results") or []:
            contents_by_id[str(item["_id"])] = item.get("contents") or {}
        if start + 50 < len(all_pids):
            time.sleep(0.15)

    items: list[NormalizedItem] = []
    for pid in all_pids:
        p = meta_by_id[pid]
        posted_iso = _iso_utc(p.get("postedAt"))
        if not posted_iso:
            continue
        title = " ".join(str(p.get("title") or "").split())
        if not title:
            continue
        contents = contents_by_id.get(pid) or {}
        plain = re.sub(r"\s+", " ", str(contents.get("plaintextMainText") or "")).strip()
        abstract = plain[:1200] if plain else title
        slug = str(p.get("slug") or "")
        post_url = f"https://www.lesswrong.com/posts/{pid}/{slug}".rstrip("/")
        ext_url = str(p.get("url") or "").strip()
        m_ax = ARXIV_RE.search(ext_url)
        arxiv_id = m_ax.group(1) if m_ax else None

        raw_html = str(contents.get("html") or "")
        hrefs = HREF_RE.findall(raw_html)
        targets: set[str] = set()
        if ext_url:
            t = normalize_outbound_target(ext_url)
            if t:
                targets.add(t)
        for href in hrefs:
            t = normalize_outbound_target(href)
            if t and t != f"lesswrong:{pid}":
                targets.add(t)

        code_urls = extract_code_urls(ext_url, " ".join(hrefs), plain)
        author_name = str(((p.get("user") or {}).get("displayName")) or "unknown").strip()
        base_score = int(p.get("baseScore") or 0)
        comment_count = int(p.get("commentCount") or 0)

        items.append(
            NormalizedItem(
                source="lesswrong",
                external_id=pid,
                version=posted_iso[:10],
                kind="blog",
                headline=title,
                content=abstract,
                canonical_url=ext_url or post_url,
                published_at=posted_iso,
                updated_at=posted_iso,
                authors=(Author(name=author_name),),
                source_tags=(tag_slug,),
                metadata={
                    "lw_id": pid,
                    "lw_url": post_url,
                    "arxiv_id": arxiv_id,
                    "topics": [tag_slug],
                },
                tldr="",
                endorsement={
                    "cited_by_count": 0,
                    "venue": "LessWrong",
                    "lw_score": base_score,
                    "lw_comments": comment_count,
                    "code_urls": code_urls,
                    "peer_review": None,
                },
                links=tuple(
                    ItemLink(dst_ref=t, link_type="hyperlink")
                    for t in sorted(targets)
                ),
            )
        )

    return FetchResult(
        items=tuple(items),
        total_results=len(meta_by_id),
        request_url=f"{GQL_URL}#tag={tag_slug}",
        truncated=len(meta_by_id) > max_results,
    )
