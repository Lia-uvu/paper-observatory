from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any

from ..models import Author, FetchResult, ItemLink, NormalizedItem


API_URL = "https://api.openalex.org/works"
SELECT_FIELDS = (
    "id,ids,type,title,abstract_inverted_index,publication_date,updated_date,"
    "referenced_works,cited_by_count,topics,authorships,primary_location,locations"
)

AI_RELEVANCE_RE = re.compile(
    r"\b("
    r"language models?|llms?|transformers?|neural networks?|deep learning|"
    r"mechanistic interpretability|interpretability|sparse autoencoders?|saes?|"
    r"activation steering|representation engineering|persona vectors?|"
    r"circuit discovery|attribution patching|transcoders?|attention heads?|"
    r"residual stream|mlp|tokens?|gpt|llama|claude|gemma|qwen|bert"
    r")\b",
    re.IGNORECASE,
)

NON_AI_VIDEO_RE = re.compile(
    r"\b(hevc|h\.264|h\.265|av1|mpeg|bitrate|video coding|transcoding|codec)\b",
    re.IGNORECASE,
)

NON_AI_HARDWARE_RE = re.compile(
    r"\b(quantum circuit|variational quantum|dc-dc|op-amp|fringe projection|bearing fault|intrusion detection)\b",
    re.IGNORECASE,
)

ARXIV_RE = re.compile(r"arxiv\.org/(?:abs|pdf|html)/([0-9]{4}\.[0-9]{4,5})(?:v\d+)?", re.I)
CODE_URL_RE = re.compile(
    r"https?://(?:github\.com|gitlab\.com|huggingface\.co)/[^\s)\],;\"'<>]+",
    re.IGNORECASE,
)


def _http_json(url: str, *, user_agent: str, timeout: float = 45.0) -> dict[str, Any]:
    headers = {"User-Agent": user_agent, "Accept": "application/json"}
    req = urllib.request.Request(url, headers=headers, method="GET")
    for attempt in range(4):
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
                time.sleep(1.5 * (2**attempt))
                continue
            raise RuntimeError(f"OpenAlex HTTP {exc.code} for {url}: {body}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < 3:
                time.sleep(1.5 * (2**attempt))
                continue
            raise RuntimeError(f"OpenAlex request failed for {url}: {exc}") from exc
    raise AssertionError("unreachable")


def short_oa_id(oa_url: str | None) -> str:
    if not oa_url:
        return ""
    return oa_url.rstrip("/").split("/")[-1]


def reconstruct_abstract(inv_idx: dict[str, list[int]] | None) -> str:
    if not inv_idx:
        return ""
    max_pos = -1
    for positions in inv_idx.values():
        if positions:
            m = max(positions)
            if m > max_pos:
                max_pos = m
    if max_pos < 0:
        return ""
    words = [""] * (max_pos + 1)
    for token, positions in inv_idx.items():
        for p in positions:
            if 0 <= p <= max_pos:
                words[p] = token
    return " ".join(w for w in words if w).strip()


def extract_arxiv_id(work: dict[str, Any]) -> str | None:
    ids = work.get("ids") or {}
    prim = work.get("primary_location") or {}
    candidates: list[Any] = [
        ids.get("arxiv"),
        ids.get("doi"),
        prim.get("landing_page_url"),
        prim.get("pdf_url"),
    ]
    for loc in work.get("locations") or []:
        if isinstance(loc, dict):
            candidates.append(loc.get("landing_page_url"))
            candidates.append(loc.get("pdf_url"))
    for c in candidates:
        if not c or not isinstance(c, str):
            continue
        m = ARXIV_RE.search(c)
        if m:
            return m.group(1)
        m2 = re.search(r"arXiv\.([0-9]{4}\.[0-9]{4,5})", c, re.I)
        if m2:
            return m2.group(1)
    return None


def _is_zenodo_ref(value: str | None) -> bool:
    s = (value or "").lower()
    return "10.5281/zenodo." in s or "zenodo.org" in s or "zenodo" in s


def is_zenodo_artifact(url: str, title: str) -> bool:
    """Return True if a Zenodo record is clearly a code/data/release packaging artifact."""
    u = (url or "").lower()
    if "10.5281/zenodo." not in u and "zenodo.org" not in u:
        return False
    tl = (title or "").lower()
    artifact_markers = (
        "(code)",
        "(project record)",
        "(derived data",
        "research data for",
        "data and code for",
        "analysis code",
        "reproducibility package",
        "supporting experimental artifacts",
        "initial release",
        "github.com",
        'data for "',
        "data for “",
    )
    if any(m in tl for m in artifact_markers):
        return True
    if re.search(r"\bv[01]\.\d+", tl):
        return True
    return False


def is_pure_zenodo(work: dict[str, Any]) -> bool:
    """Return True when a work only lives on Zenodo (no arXiv or other venue/repository)."""
    if extract_arxiv_id(work):
        return False
    ids = work.get("ids") or {}
    doi = str(ids.get("doi") or "")
    has_zenodo = _is_zenodo_ref(doi)
    has_other_location = False

    locs: list[dict[str, Any]] = []
    prim = work.get("primary_location")
    if isinstance(prim, dict):
        locs.append(prim)
    for loc in work.get("locations") or []:
        if isinstance(loc, dict):
            locs.append(loc)

    for loc in locs:
        landing = str(loc.get("landing_page_url") or "")
        pdf = str(loc.get("pdf_url") or "")
        src_name = str(((loc.get("source") or {}).get("display_name")) or "")
        if _is_zenodo_ref(landing) or _is_zenodo_ref(pdf) or _is_zenodo_ref(src_name):
            has_zenodo = True
        elif landing or pdf or src_name:
            has_other_location = True

    return has_zenodo and not has_other_location


def extract_code_urls(*texts: str) -> list[str]:
    seen: list[str] = []
    seen_set: set[str] = set()
    for text in texts:
        if not text:
            continue
        for match in CODE_URL_RE.findall(text):
            cleaned = match.rstrip(".,:;)]}>\"'")
            if cleaned and cleaned not in seen_set:
                seen_set.add(cleaned)
                seen.append(cleaned)
    return seen


def _clean_doi(raw_doi: str | None) -> str:
    if not raw_doi:
        return ""
    return (
        raw_doi.strip()
        .removeprefix("https://doi.org/")
        .removeprefix("http://doi.org/")
        .strip()
    )


def _iso_date(value: str | None, fallback: str = "") -> str:
    text = (value or "").strip()
    if not text:
        return fallback
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        return f"{text}T00:00:00Z"
    if "T" in text:
        if text.endswith("Z") or "+" in text[10:]:
            return text[:19] + "Z" if "+" not in text[10:] else text
        return text[:19] + "Z"
    return f"{text[:10]}T00:00:00Z"


def normalize_work(
    work: dict[str, Any],
    *,
    kind: str = "paper",
    allow_pure_zenodo: bool = False,
    passive: bool = False,
) -> NormalizedItem | None:
    if (work.get("type") or "").lower() in {"dataset", "software"}:
        return None
    oa_id = short_oa_id(work.get("id"))
    if not oa_id:
        return None
    title = " ".join((work.get("title") or "").split())
    abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
    if not title or not abstract:
        return None

    prim_loc = work.get("primary_location") or {}
    arxiv_id = extract_arxiv_id(work)
    landing_url = str(
        prim_loc.get("landing_page_url")
        or (f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else work.get("id") or "")
    )
    if not allow_pure_zenodo and (is_pure_zenodo(work) or is_zenodo_artifact(landing_url, title)):
        return None

    if not passive:
        text = f"{title}\n{abstract}"
        if NON_AI_VIDEO_RE.search(text) and not re.search(
            r"\b(language model|llm|transformer|interpretability|sparse autoencoder)\b",
            text,
            re.I,
        ):
            return None
        if NON_AI_HARDWARE_RE.search(text) and not re.search(
            r"\b(language model|llm|transformer)\b",
            text,
            re.I,
        ):
            return None
        if not AI_RELEVANCE_RE.search(text):
            return None

    topics = [
        str(t.get("display_name"))
        for t in (work.get("topics") or [])[:3]
        if t.get("display_name")
    ]
    authors: list[Author] = []
    institutions: list[str] = []
    for auth in (work.get("authorships") or [])[:12]:
        aname = str(((auth.get("author") or {}).get("display_name")) or "").strip()
        inst_names: list[str] = []
        for inst in auth.get("institutions") or []:
            iname = str(inst.get("display_name") or "").strip()
            if iname:
                inst_names.append(iname)
                if iname not in institutions:
                    institutions.append(iname)
        if aname:
            authors.append(Author(name=aname, affiliation="; ".join(inst_names[:2])))

    pub_date = _iso_date(work.get("publication_date"))
    if not pub_date:
        return None
    upd_date = _iso_date(work.get("updated_date"), fallback=pub_date)
    venue = str(((prim_loc.get("source") or {}).get("display_name")) or "").strip()
    doi = _clean_doi((work.get("ids") or {}).get("doi"))
    code_urls = extract_code_urls(abstract)

    links: list[ItemLink] = []
    seen_refs: set[str] = set()
    for ref in work.get("referenced_works") or []:
        ref_short = short_oa_id(ref)
        if not ref_short:
            continue
        dst_ref = f"openalex:{ref_short}"
        if dst_ref not in seen_refs:
            seen_refs.add(dst_ref)
            links.append(ItemLink(dst_ref=dst_ref, link_type="citation"))

    endorsement = {
        "cited_by_count": int(work.get("cited_by_count") or 0),
        "venue": venue or None,
        "lw_score": None,
        "lw_comments": None,
        "code_urls": code_urls,
        "peer_review": None,
    }
    metadata: dict[str, Any] = {
        "openalex_id": oa_id,
        "arxiv_id": arxiv_id,
        "doi": doi or None,
        "topics": topics,
        "institutions": institutions[:5],
        "work_type": work.get("type") or "",
    }
    if passive:
        metadata["passive_ingest"] = True

    return NormalizedItem(
        source="openalex",
        external_id=oa_id,
        version=upd_date[:10],
        kind=kind,
        headline=title,
        content=abstract,
        canonical_url=landing_url,
        published_at=pub_date,
        updated_at=upd_date,
        authors=tuple(authors),
        source_tags=tuple(topics),
        metadata=metadata,
        tldr="",
        endorsement=endorsement,
        links=tuple(links),
    )


def build_query_url(
    search_query: str,
    *,
    since: datetime,
    until: datetime,
    page: int = 1,
    per_page: int = 200,
) -> str:
    from_date = since.astimezone(timezone.utc).strftime("%Y-%m-%d")
    to_date = until.astimezone(timezone.utc).strftime("%Y-%m-%d")
    params = urllib.parse.urlencode(
        {
            "filter": (
                f"title_and_abstract.search:{search_query},"
                f"from_publication_date:{from_date},"
                f"to_publication_date:{to_date}"
            ),
            "select": SELECT_FIELDS,
            "per-page": str(per_page),
            "page": str(page),
        }
    )
    return f"{API_URL}?{params}"


def fetch_query(
    search_query: str,
    *,
    since: datetime,
    until: datetime,
    max_results: int,
    user_agent: str,
    kind: str = "paper",
    allow_pure_zenodo: bool = False,
) -> FetchResult:
    per_page = min(200, max(1, max_results))
    items: list[NormalizedItem] = []
    seen_ids: set[str] = set()
    total_results = 0
    first_url = ""
    page = 1
    exhausted = False

    while len(items) < max_results:
        url = build_query_url(
            search_query,
            since=since,
            until=until,
            page=page,
            per_page=per_page,
        )
        if not first_url:
            first_url = url
        payload = _http_json(url, user_agent=user_agent)
        if page == 1:
            total_results = int((payload.get("meta") or {}).get("count") or 0)
        results = payload.get("results") or []
        if not results:
            exhausted = True
            break
        for work in results:
            item = normalize_work(work, kind=kind, allow_pure_zenodo=allow_pure_zenodo)
            if item is None or item.item_id in seen_ids:
                continue
            seen_ids.add(item.item_id)
            items.append(item)
            if len(items) >= max_results:
                break
        if len(results) < per_page or page * per_page >= total_results:
            exhausted = True
            break
        page += 1
        time.sleep(0.15)

    return FetchResult(
        items=tuple(items),
        total_results=total_results,
        request_url=first_url,
        truncated=not exhausted and len(items) >= max_results,
    )


def fetch_works_by_dois(
    dois: list[str],
    *,
    user_agent: str,
    kind: str = "paper",
    allow_pure_zenodo: bool = True,
) -> list[NormalizedItem]:
    """Passively fetch specific DOIs (e.g., Zenodo records linked by LessWrong)."""
    clean = [
        d.strip().removeprefix("https://doi.org/").removeprefix("http://doi.org/")
        for d in dois
        if d
    ]
    if not clean:
        return []
    out: list[NormalizedItem] = []
    seen: set[str] = set()
    for start in range(0, len(clean), 50):
        batch = clean[start : start + 50]
        params = urllib.parse.urlencode(
            {
                "filter": "doi:" + "|".join(batch),
                "select": SELECT_FIELDS,
                "per-page": "50",
            }
        )
        url = f"{API_URL}?{params}"
        payload = _http_json(url, user_agent=user_agent)
        for work in payload.get("results") or []:
            item = normalize_work(
                work,
                kind=kind,
                allow_pure_zenodo=allow_pure_zenodo,
                passive=True,
            )
            if item is not None and item.item_id not in seen:
                seen.add(item.item_id)
                out.append(item)
        if start + 50 < len(clean):
            time.sleep(0.15)
    return out


def fetch_works_by_ids(
    oa_ids: list[str],
    *,
    user_agent: str,
    kind: str = "paper",
    allow_pure_zenodo: bool = True,
) -> list[NormalizedItem]:
    """Passively fetch specific OpenAlex work IDs (e.g., cited by main corpus or LW)."""
    clean_ids = [oid.removeprefix("openalex:") for oid in oa_ids if oid]
    if not clean_ids:
        return []
    out: list[NormalizedItem] = []
    seen: set[str] = set()
    for start in range(0, len(clean_ids), 50):
        batch = clean_ids[start : start + 50]
        params = urllib.parse.urlencode(
            {
                "filter": "openalex:" + "|".join(batch),
                "select": SELECT_FIELDS,
                "per-page": "50",
            }
        )
        url = f"{API_URL}?{params}"
        payload = _http_json(url, user_agent=user_agent)
        for work in payload.get("results") or []:
            item = normalize_work(
                work,
                kind=kind,
                allow_pure_zenodo=allow_pure_zenodo,
                passive=True,
            )
            if item is not None and item.item_id not in seen:
                seen.add(item.item_id)
                out.append(item)
        if start + 50 < len(clean_ids):
            time.sleep(0.15)
    return out
