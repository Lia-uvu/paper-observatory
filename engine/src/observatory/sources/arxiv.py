from __future__ import annotations

import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

from ..models import Author, FetchResult, NormalizedItem


API_URL = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
OPENSEARCH = "{http://a9.com/-/spec/opensearch/1.1/}"
VERSION_RE = re.compile(r"^(?P<base>.+?)(?P<version>v\d+)$")


def _clean_text(value: str | None) -> str:
    return " ".join((value or "").split())


def _arxiv_date(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y%m%d%H%M")


def build_query_url(
    search_query: str,
    *,
    since: datetime,
    until: datetime,
    start: int = 0,
    max_results: int = 100,
) -> str:
    date_filter = f"submittedDate:[{_arxiv_date(since)} TO {_arxiv_date(until)}]"
    scoped_query = f"({search_query}) AND {date_filter}"
    params = urllib.parse.urlencode(
        {
            "search_query": scoped_query,
            "start": start,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
    )
    return f"{API_URL}?{params}"


def parse_feed(data: bytes, *, kind: str = "paper", request_url: str = "") -> FetchResult:
    root = ET.fromstring(data)
    total_text = root.findtext(f"{OPENSEARCH}totalResults") or "0"
    items: list[NormalizedItem] = []

    for entry in root.findall(f"{ATOM}entry"):
        raw_id = _clean_text(entry.findtext(f"{ATOM}id"))
        if "/abs/" not in urllib.parse.urlparse(raw_id).path:
            summary = _clean_text(entry.findtext(f"{ATOM}summary"))
            raise ValueError(f"arXiv API returned a non-article entry: {summary or raw_id}")
        path_id = urllib.parse.urlparse(raw_id).path.removeprefix("/abs/")
        match = VERSION_RE.match(path_id)
        external_id = match.group("base") if match else path_id
        version = match.group("version") if match else "v1"

        links = entry.findall(f"{ATOM}link")
        abs_url = next(
            (link.attrib.get("href", "") for link in links if link.attrib.get("rel") == "alternate"),
            f"https://arxiv.org/abs/{external_id}",
        )
        pdf_url = next(
            (
                link.attrib.get("href", "")
                for link in links
                if link.attrib.get("rel") == "related" and link.attrib.get("title") == "pdf"
            ),
            "",
        )
        license_url = next(
            (link.attrib.get("href", "") for link in links if link.attrib.get("rel") == "license"),
            "",
        )

        authors: list[Author] = []
        for author in entry.findall(f"{ATOM}author"):
            authors.append(
                Author(
                    name=_clean_text(author.findtext(f"{ATOM}name")),
                    affiliation=_clean_text(author.findtext(f"{ARXIV}affiliation")),
                )
            )

        categories = tuple(
            category.attrib["term"]
            for category in entry.findall(f"{ATOM}category")
            if category.attrib.get("term")
        )
        primary = entry.find(f"{ARXIV}primary_category")
        primary_category = primary.attrib.get("term", "") if primary is not None else ""
        doi = _clean_text(entry.findtext(f"{ARXIV}doi"))
        journal_ref = _clean_text(entry.findtext(f"{ARXIV}journal_ref"))
        comment = _clean_text(entry.findtext(f"{ARXIV}comment"))

        items.append(
            NormalizedItem(
                source="arxiv",
                external_id=external_id,
                version=version,
                kind=kind,
                headline=_clean_text(entry.findtext(f"{ATOM}title")),
                content=_clean_text(entry.findtext(f"{ATOM}summary")),
                canonical_url=f"https://arxiv.org/abs/{external_id}",
                published_at=_clean_text(entry.findtext(f"{ATOM}published")),
                updated_at=_clean_text(entry.findtext(f"{ATOM}updated")),
                authors=tuple(authors),
                source_tags=categories,
                metadata={
                    "abs_version_url": abs_url,
                    "pdf_url": pdf_url,
                    "license_url": license_url,
                    "primary_category": primary_category,
                    "categories": list(categories),
                    "doi": doi,
                    "journal_ref": journal_ref,
                    "comment": comment,
                },
            )
        )

    return FetchResult(items=tuple(items), total_results=int(total_text), request_url=request_url)


def fetch_query(
    search_query: str,
    *,
    since: datetime,
    until: datetime,
    max_results: int,
    user_agent: str,
    timeout: float = 30,
    kind: str = "paper",
) -> FetchResult:
    url = build_query_url(
        search_query,
        since=since,
        until=until,
        max_results=max_results,
    )
    request = urllib.request.Request(url, headers={"User-Agent": user_agent, "Accept": "application/atom+xml"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return parse_feed(response.read(), kind=kind, request_url=url)
