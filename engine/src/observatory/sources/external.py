from __future__ import annotations

import html as html_lib
import json
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


LW_GQL_URL = "https://www.lesswrong.com/graphql"
OPENREVIEW_API2 = "https://api2.openreview.net"
DEFAULT_UA = "observatory/0.2 (mailto:observatory@local)"
MAX_FULLTEXT_CHARS = 120_000


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 20.0,
    user_agent: str = DEFAULT_UA,
) -> dict[str, Any]:
    headers = {
        "User-Agent": user_agent,
        "Accept": "application/json",
    }
    data: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _http_bytes(
    url: str,
    *,
    timeout: float = 30.0,
    user_agent: str = DEFAULT_UA,
) -> tuple[bytes, str]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": user_agent, "Accept": "*/*"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        ctype = str(resp.headers.get("Content-Type") or "")
        return resp.read(), ctype


def fetch_lesswrong_comments(
    post_id: str,
    *,
    limit: int = 8,
    timeout: float = 20.0,
    user_agent: str = DEFAULT_UA,
) -> list[dict[str, Any]]:
    """Fetch top LessWrong comments for a post via GraphQL, returning [] on errors."""
    pid = post_id.removeprefix("lesswrong:").strip()
    if not pid:
        return []
    query = """
    query PostTopComments($postId: String, $limit: Int) {
      comments(input: { terms: { view: "postCommentsTop", postId: $postId, limit: $limit } }) {
        results {
          _id
          baseScore
          postedAt
          user {
            displayName
          }
          contents {
            plaintextMainText
          }
        }
      }
    }
    """
    try:
        res = _http_json(
            LW_GQL_URL,
            method="POST",
            payload={"query": query, "variables": {"postId": pid, "limit": limit}},
            timeout=timeout,
            user_agent=user_agent,
        )
        rows = (((res.get("data") or {}).get("comments") or {}).get("results") or [])
    except Exception:
        return []

    out: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        text = str(((row.get("contents") or {}).get("plaintextMainText")) or "").strip()
        if len(text) < 40:
            continue
        user = row.get("user") or {}
        out.append(
            {
                "id": str(row.get("_id") or ""),
                "score": int(row.get("baseScore") or 0),
                "author": str(user.get("displayName") or "anon"),
                "posted_at": str(row.get("postedAt") or "")[:10],
                "text": text[:800],
            }
        )
    out.sort(key=lambda c: (-c["score"], c["id"]))
    return out[:limit]


def fetch_lesswrong_post_body(
    post_id: str,
    *,
    timeout: float = 20.0,
    user_agent: str = DEFAULT_UA,
) -> str:
    """Fetch plaintext body of a LessWrong post via GraphQL."""
    pid = post_id.removeprefix("lesswrong:").strip()
    if not pid:
        return ""
    query = """
    query PostBody($postId: String) {
      post(input: { selector: { _id: $postId } }) {
        result {
          _id
          title
          contents {
            plaintextMainText
          }
        }
      }
    }
    """
    try:
        res = _http_json(
            LW_GQL_URL,
            method="POST",
            payload={"query": query, "variables": {"postId": pid}},
            timeout=timeout,
            user_agent=user_agent,
        )
        result = (((res.get("data") or {}).get("post") or {}).get("result") or {})
        return str(((result.get("contents") or {}).get("plaintextMainText")) or "").strip()
    except Exception:
        return ""


def _norm_title(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _or_val(field: Any) -> str:
    if isinstance(field, dict) and "value" in field:
        field = field["value"]
    if isinstance(field, list):
        return ", ".join(str(x) for x in field if x)
    return str(field or "").strip()


def fetch_openreview_weaknesses(
    title: str,
    *,
    timeout: float = 20.0,
    user_agent: str = DEFAULT_UA,
) -> list[dict[str, Any]]:
    """Search OpenReview API v2 by title and extract review weaknesses/limitations."""
    norm_target = _norm_title(title)
    if not norm_target:
        return []
    q = urllib.parse.quote(title.strip())
    search_url = f"{OPENREVIEW_API2}/notes/search?term={q}&limit=3&content=title"
    try:
        search_res = _http_json(search_url, timeout=timeout, user_agent=user_agent)
        notes = search_res.get("notes") or []
    except Exception:
        return []

    forum_id = ""
    target_tokens = set(norm_target.split())
    for note in notes:
        if not isinstance(note, dict):
            continue
        content = note.get("content") or {}
        cand_title = _norm_title(_or_val(content.get("title")))
        if not cand_title:
            continue
        cand_tokens = set(cand_title.split())
        overlap = len(target_tokens & cand_tokens) / max(len(target_tokens | cand_tokens), 1)
        if cand_title == norm_target or overlap >= 0.85:
            forum_id = str(note.get("forum") or note.get("id") or "")
            if forum_id:
                break
    if not forum_id:
        return []

    try:
        forum_res = _http_json(
            f"{OPENREVIEW_API2}/notes?forum={urllib.parse.quote(forum_id)}",
            timeout=timeout,
            user_agent=user_agent,
        )
        all_notes = forum_res.get("notes") or []
    except Exception:
        return []

    reviews: list[dict[str, Any]] = []
    for note in all_notes:
        if not isinstance(note, dict):
            continue
        content = note.get("content") or {}
        if not isinstance(content, dict):
            continue
        weaknesses = _or_val(content.get("weaknesses") or content.get("weakness"))
        limitations = _or_val(content.get("limitations"))
        summary = _or_val(content.get("summary"))
        rating = _or_val(content.get("rating") or content.get("recommendation"))
        soundness = _or_val(content.get("soundness"))
        if not (weaknesses or limitations):
            continue
        reviews.append(
            {
                "forum": forum_id,
                "rating": rating,
                "soundness": soundness,
                "summary": summary[:400],
                "weaknesses": weaknesses[:900],
                "limitations": limitations[:500],
            }
        )
    return reviews


class _ReadableHTMLParser(HTMLParser):
    """Lightweight stdlib HTML-to-text extractor stripping boilerplate and scripts."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "nav", "header", "footer"})
    _BLOCK_TAGS = frozenset(
        {"p", "div", "section", "article", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._chunks.append("\n")
        if self._skip_depth == 0 and t in {"h1", "h2", "h3", "h4"}:
            self._chunks.append("#" * int(t[1]) + " ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        self._chunks.append(data)

    def text(self) -> str:
        raw = html_lib.unescape("".join(self._chunks))
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
        out: list[str] = []
        blank = 0
        for ln in lines:
            if not ln:
                blank += 1
                if blank <= 1 and out:
                    out.append("")
            else:
                blank = 0
                out.append(ln)
        return "\n".join(out).strip()


def _extract_arxiv_id(item: dict[str, Any]) -> str:
    iid = str(item.get("item_id") or "")
    if iid.startswith("arxiv:"):
        return iid.split(":", 1)[1].strip()
    meta = item.get("metadata") or {}
    if isinstance(meta, dict) and meta.get("arxiv_id"):
        return str(meta["arxiv_id"]).strip()
    url = str(item.get("canonical_url") or "")
    m = re.search(r"arxiv\.org/(?:abs|pdf|html)/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?)", url, re.I)
    if m:
        return m.group(1)
    return ""


def _extract_pdf_text(pdf_bytes: bytes) -> str | None:
    with tempfile.TemporaryDirectory(prefix="obs_pdf_") as tmpdir:
        pdf_path = Path(tmpdir) / "paper.pdf"
        pdf_path.write_bytes(pdf_bytes)
        pdftotext = shutil.which("pdftotext")
        if pdftotext:
            proc = subprocess.run(
                [pdftotext, str(pdf_path), "-"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        try:
            import pypdf  # type: ignore[import-not-found]

            reader = pypdf.PdfReader(str(pdf_path))
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
            joined = "\n\n".join(p for p in pages if p)
            if joined.strip():
                return joined.strip()
        except Exception:
            pass
    return None


def fetch_clean_fulltext(
    item: dict[str, Any],
    *,
    timeout: float = 30.0,
    user_agent: str = DEFAULT_UA,
) -> dict[str, Any]:
    """Fetch cleaned fulltext for an item (LessWrong -> arXiv HTML -> temp PDF -> abstract fallback)."""
    iid = str(item.get("item_id") or "")
    url = str(item.get("canonical_url") or "")
    abstract = str(item.get("content") or "").strip()

    if iid.startswith("lesswrong:"):
        body = fetch_lesswrong_post_body(iid, timeout=timeout, user_agent=user_agent)
        comments = fetch_lesswrong_comments(iid, timeout=timeout, user_agent=user_agent)
        if body:
            return {
                "status": "ok",
                "source": "lesswrong",
                "text": body[:MAX_FULLTEXT_CHARS],
                "comments": comments,
                "url": url,
                "note": "",
            }
        return {
            "status": "fallback",
            "source": "abstract_only",
            "text": abstract,
            "comments": comments,
            "url": url,
            "note": "LessWrong GraphQL returned empty post body; fell back to stored excerpt.",
        }

    arxiv_id = _extract_arxiv_id(item)
    if arxiv_id:
        html_url = f"https://arxiv.org/html/{arxiv_id}"
        try:
            raw_bytes, ctype = _http_bytes(html_url, timeout=timeout, user_agent=user_agent)
            if "html" in ctype.lower() or b"<html" in raw_bytes[:512].lower():
                parser = _ReadableHTMLParser()
                parser.feed(raw_bytes.decode("utf-8", errors="replace"))
                cleaned = parser.text()
                if len(cleaned) >= 1500:
                    return {
                        "status": "ok",
                        "source": "arxiv_html",
                        "text": cleaned[:MAX_FULLTEXT_CHARS],
                        "comments": [],
                        "url": html_url,
                        "note": "",
                    }
        except Exception:
            pass

    pdf_candidates: list[str] = []
    if arxiv_id:
        pdf_candidates.append(f"https://arxiv.org/pdf/{arxiv_id}.pdf")
    meta = item.get("metadata") or {}
    if isinstance(meta, dict):
        for key in ("pdf_url", "open_access_pdf_url"):
            val = str(meta.get(key) or "").strip()
            if val:
                pdf_candidates.append(val)
    if url.lower().endswith(".pdf"):
        pdf_candidates.append(url)

    for pdf_url in pdf_candidates:
        try:
            pdf_bytes, ctype = _http_bytes(pdf_url, timeout=timeout, user_agent=user_agent)
            if not pdf_bytes.startswith(b"%PDF") and "pdf" not in ctype.lower():
                continue
            extracted = _extract_pdf_text(pdf_bytes)
            if extracted and len(extracted) >= 500:
                return {
                    "status": "ok",
                    "source": "pdf",
                    "text": extracted[:MAX_FULLTEXT_CHARS],
                    "comments": [],
                    "url": pdf_url,
                    "note": "Extracted from temporary PDF (deleted immediately after parsing).",
                }
            return {
                "status": "fallback",
                "source": "abstract_only",
                "text": abstract,
                "comments": [],
                "url": pdf_url,
                "note": f"PDF found ({pdf_url}) but neither pdftotext nor pypdf is available to parse it.",
            }
        except Exception:
            continue

    return {
        "status": "fallback",
        "source": "abstract_only",
        "text": abstract,
        "comments": [],
        "url": url,
        "note": "No arXiv HTML or downloadable PDF available; fell back to abstract.",
    }
