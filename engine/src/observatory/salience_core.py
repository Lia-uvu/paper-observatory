from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


_PREPRINT_EXACT_LOWER = frozenset({
    "arxiv",
    "lesswrong",
    "zenodo",
    "biorxiv",
    "research square",
    "preprints.org",
    "figshare",
    "open science framework",
    "osf",
    "osf preprints",
    "chemrxiv",
    "psyarxiv",
    "medrxiv",
    "hal",
    "philpapers",
    "philsci-archive",
    "pirsa",
    "era",
})

_PREPRINT_PATTERNS = (
    re.compile(r"\barxiv\b", re.IGNORECASE),
    re.compile(r"\blesswrong\b", re.IGNORECASE),
    re.compile(r"\bzenodo\b", re.IGNORECASE),
    re.compile(r"\bbiorxiv\b", re.IGNORECASE),
    re.compile(r"\bresearch square\b", re.IGNORECASE),
    re.compile(r"\bpreprints\.org\b", re.IGNORECASE),
    re.compile(r"\bfigshare\b", re.IGNORECASE),
    re.compile(r"\bopen science framework\b", re.IGNORECASE),
    re.compile(r"\bosf(?:\s+preprints)?\b", re.IGNORECASE),
    re.compile(r"\bchemrxiv\b", re.IGNORECASE),
    re.compile(r"\bpsyarxiv\b", re.IGNORECASE),
    re.compile(r"\bmedrxiv\b", re.IGNORECASE),
    re.compile(r"\bhal\b", re.IGNORECASE),
    re.compile(r"\bphilpapers\b", re.IGNORECASE),
    re.compile(r"\bphilsci-archive\b", re.IGNORECASE),
    re.compile(r"\beprints\b", re.IGNORECASE),
)

_PEER_REVIEWED_EXACT_LOWER = frozenset({
    "underline science inc.",
    "transactions on machine learning research",
    "proceedings of machine learning research",
    "journal of machine learning research",
    "international conference on machine learning",
    "advances in neural information processing systems",
    "international conference on learning representations",
    "nature",
    "nature machine intelligence",
    "nature communications",
    "science",
    "proceedings of the national academy of sciences",
    "pnas",
    "scientific reports",
    "plos computational biology",
    "bioinformatics",
    "briefings in bioinformatics",
    "npj digital medicine",
    "journal of cheminformatics",
    "neurocomputing",
    "computational linguistics",
    "machine learning",
    "uncertainty in artificial intelligence",
    "international conference on artificial intelligence and statistics",
    "journal of neuroscience",
})

_PEER_REVIEWED_PATTERNS = (
    re.compile(r"\bicml\b", re.IGNORECASE),
    re.compile(r"\bneurips\b", re.IGNORECASE),
    re.compile(r"\bneural information processing systems\b", re.IGNORECASE),
    re.compile(r"\biclr\b", re.IGNORECASE),
    re.compile(r"\binternational conference on learning representations\b", re.IGNORECASE),
    re.compile(r"\bassociation for computational linguistics\b", re.IGNORECASE),
    re.compile(r"\bemnlp\b", re.IGNORECASE),
    re.compile(r"\bempirical methods in natural language processing\b", re.IGNORECASE),
    re.compile(r"\bnaacl\b", re.IGNORECASE),
    re.compile(r"\baaai\b", re.IGNORECASE),
    re.compile(r"\bijcai\b", re.IGNORECASE),
    re.compile(r"\bcvprw?\b", re.IGNORECASE),
    re.compile(r"\bconference on computer vision and pattern recognition\b", re.IGNORECASE),
    re.compile(r"\biccv\b", re.IGNORECASE),
    re.compile(r"\beccv\b", re.IGNORECASE),
    re.compile(r"\bsigkdd\b|\(kdd\)", re.IGNORECASE),
    re.compile(r"\bcikm\b", re.IGNORECASE),
    re.compile(r"\bthe web conference\b|\bwww\b", re.IGNORECASE),
    re.compile(r"\bpmlr\b|\bproceedings of machine learning research\b", re.IGNORECASE),
    re.compile(r"\btmlr\b|\btransactions on machine learning research\b", re.IGNORECASE),
    re.compile(r"\bjmlr\b|\bjournal of machine learning research\b", re.IGNORECASE),
    re.compile(r"\bunderline science inc\.?\b", re.IGNORECASE),
    re.compile(r"\bieee transactions on\b", re.IGNORECASE),
    re.compile(r"\bacm conference on\b", re.IGNORECASE),
    re.compile(r"\bfindings of .*(?:acl|emnlp|naacl)\b", re.IGNORECASE),
)


@dataclass(frozen=True)
class SalienceResult:
    domain_id: str
    snapshot_at: str
    total: int
    landmarks: int
    challengers: int
    endorsed: int
    unverified: int


@dataclass(frozen=True)
class SalienceItemRecord:
    item_id: str
    role: str
    landmark_score: float
    challenger_score: float
    taste_score: float | None
    is_fresh: bool
    features: dict[str, Any]


@dataclass(frozen=True)
class SalienceComputation:
    records: list[SalienceItemRecord]
    counts: dict[str, int]


def is_preprint_repo(venue: str) -> bool:
    norm = (venue or "").strip().lower()
    if not norm:
        return False
    if norm in _PREPRINT_EXACT_LOWER:
        return True
    return any(pat.search(norm) for pat in _PREPRINT_PATTERNS)


def _has_truthy_peer_review(peer_review: Any) -> bool:
    if peer_review is None or peer_review is False or peer_review == 0:
        return False
    if isinstance(peer_review, str):
        return bool(peer_review.strip())
    if isinstance(peer_review, (list, dict, set, tuple)):
        return len(peer_review) > 0
    return bool(peer_review)


def is_peer_reviewed_venue(venue: str, peer_review: Any = None) -> bool:
    norm = (venue or "").strip().lower()
    if is_preprint_repo(norm):
        return False
    if _has_truthy_peer_review(peer_review):
        return True
    if not norm:
        return False
    if norm in _PEER_REVIEWED_EXACT_LOWER:
        return True
    return any(pat.search(norm) for pat in _PEER_REVIEWED_PATTERNS)


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _age_days(event_ts: str | None, snapshot_dt: datetime) -> float:
    if not event_ts:
        return 180.0
    try:
        parsed = _parse_time(event_ts)
    except ValueError:
        return 180.0
    return max(0.0, (snapshot_dt - parsed).total_seconds() / 86400.0)


def _parse_json_dict(raw: str | None) -> dict[str, Any]:
    try:
        data = json.loads(raw or "{}")
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def resolve_link_targets(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, int], dict[str, int]]:
    id_to_idx: dict[str, int] = {}
    arxiv_to_idx: dict[str, int] = {}
    for idx, row in enumerate(rows):
        item_id = str(row["item_id"])
        id_to_idx[item_id] = idx
        if item_id.startswith("arxiv:"):
            arxiv_to_idx[item_id.split(":", 1)[1]] = idx
        if item_id.startswith("lesswrong:"):
            id_to_idx.setdefault(f"lw:{item_id.split(':', 1)[1]}", idx)
        meta = _parse_json_dict(row["metadata_json"])
        ax = meta.get("arxiv_id")
        if ax:
            arxiv_to_idx.setdefault(str(ax), idx)
        oa = meta.get("openalex_id")
        if oa:
            id_to_idx.setdefault(f"openalex:{oa}", idx)
            id_to_idx.setdefault(f"oa:{oa}", idx)
    return id_to_idx, arxiv_to_idx


def compute_citerank(
    n: int,
    out_edges: list[list[int]],
    ages: list[float],
    *,
    tau_days: float,
    alpha: float = 0.5,
    iterations: int = 30,
) -> list[float]:
    if n == 0:
        return []
    tau = max(tau_days, 1.0)
    raw_p0 = [math.exp(-ages[i] / tau) for i in range(n)]
    p0_sum = sum(raw_p0)
    if p0_sum <= 0.0:
        p0 = [1.0 / n] * n
    else:
        p0 = [v / p0_sum for v in raw_p0]

    rank = list(p0)
    for _ in range(iterations):
        nxt = [0.0] * n
        dangling_mass = 0.0
        for u in range(n):
            targets = out_edges[u]
            if not targets:
                dangling_mass += rank[u]
                continue
            share = alpha * rank[u] / len(targets)
            for v in targets:
                nxt[v] += share
        teleport = (1.0 - alpha) + alpha * dangling_mass
        for v in range(n):
            nxt[v] += teleport * p0[v]
        rank = nxt
    return rank


def rrf_contributions(
    indices: list[int],
    values: list[float],
    item_ids: list[str],
    *,
    rrf_k: int,
) -> dict[int, float]:
    """Assign 1-based rank among indices with positive value and map to 1/(k + rank)."""
    positives = [idx for idx in indices if values[idx] > 0.0]
    if not positives:
        return {}
    positives.sort(key=lambda idx: (-values[idx], item_ids[idx]))
    return {
        idx: 1.0 / (rrf_k + rank)
        for rank, idx in enumerate(positives, start=1)
    }


def lw_subset_percentiles(
    n: int,
    kinds: list[str],
    lw_scores: list[int],
    lw_comments: list[int],
) -> list[float]:
    """Rank LessWrong items within the LW subset by score and comment percentiles."""
    lw_indices = [
        i
        for i in range(n)
        if (kinds[i] == "lesswrong" or lw_scores[i] > 0 or lw_comments[i] > 0)
        and (lw_scores[i] > 0 or lw_comments[i] > 0)
    ]
    out = [0.0] * n
    m = len(lw_indices)
    if m == 0:
        return out

    by_score = sorted(lw_indices, key=lambda i: (lw_scores[i], i))
    score_pct = {idx: (pos + 1) / m for pos, idx in enumerate(by_score)}
    by_comments = sorted(lw_indices, key=lambda i: (lw_comments[i], i))
    comment_pct = {idx: (pos + 1) / m for pos, idx in enumerate(by_comments)}

    for idx in lw_indices:
        # Weight comments slightly higher than raw karma since active debate indicates substance.
        out[idx] = 0.45 * score_pct[idx] + 0.55 * comment_pct[idx]
    return out


def compute_salience_records(
    items: list[dict[str, Any]],
    links: list[tuple[str, str]],
    *,
    snapshot_at: str,
    prev_ids: set[str] | None,
    taste_by_item: dict[str, float],
    cold_start_days: int = 60,
    citerank_tau_days: float = 90.0,
    rrf_k: int = 60,
) -> SalienceComputation:
    """Compute Layer 2A deterministic dual-lane + RRF salience records."""
    n = len(items)
    counts = {"landmark": 0, "challenger": 0, "endorsed": 0, "unverified": 0}
    if n == 0:
        return SalienceComputation(records=[], counts=counts)

    snapshot_dt = _parse_time(snapshot_at)
    item_ids = [str(r["item_id"]) for r in items]
    cluster_of = [str(r["cluster_id"]) for r in items]
    kinds = [str(r["kind"]) for r in items]
    ages = [_age_days(r["event_ts"], snapshot_dt) for r in items]
    is_new_in_snapshot = [
        (item_ids[i] not in prev_ids) if prev_ids is not None else False
        for i in range(n)
    ]
    is_fresh = [
        (ages[i] <= float(cold_start_days)) or is_new_in_snapshot[i]
        for i in range(n)
    ]

    cited_by_count: list[int] = [0] * n
    venues: list[str] = [""] * n
    preprint_flags: list[bool] = [False] * n
    peer_reviewed_flags: list[bool] = [False] * n
    lw_scores: list[int] = [0] * n
    lw_comments: list[int] = [0] * n
    code_urls_list: list[list[str]] = [[] for _ in range(n)]

    for i, row in enumerate(items):
        end = _parse_json_dict(row["endorsement_json"])
        cited_by_count[i] = max(0, int(end.get("cited_by_count") or 0))
        venue = str(end.get("venue") or "").strip()
        venues[i] = venue
        preprint_flags[i] = is_preprint_repo(venue)
        peer_reviewed_flags[i] = is_peer_reviewed_venue(venue, end.get("peer_review"))
        raw_lw_s = end.get("lw_score")
        raw_lw_c = end.get("lw_comments")
        lw_scores[i] = max(0, int(raw_lw_s)) if raw_lw_s is not None else 0
        lw_comments[i] = max(0, int(raw_lw_c)) if raw_lw_c is not None else 0
        code_urls_list[i] = [str(u) for u in (end.get("code_urls") or []) if u]

    id_to_idx, arxiv_to_idx = resolve_link_targets(items)
    out_edges_set: list[set[int]] = [set() for _ in range(n)]
    in_edges_set: list[set[int]] = [set() for _ in range(n)]
    outgoing_refs: list[set[str]] = [set() for _ in range(n)]

    for src_id, dst_ref in links:
        src_idx = id_to_idx.get(src_id)
        if src_idx is None:
            continue
        outgoing_refs[src_idx].add(dst_ref)
        target_idx = id_to_idx.get(dst_ref)
        if target_idx is None and dst_ref.startswith("arxiv:"):
            target_idx = arxiv_to_idx.get(dst_ref.split(":", 1)[1])
        if target_idx is not None and target_idx != src_idx:
            out_edges_set[src_idx].add(target_idx)
            in_edges_set[target_idx].add(src_idx)

    out_edges = [sorted(s) for s in out_edges_set]
    in_cites = [len(s) for s in in_edges_set]
    intra_cluster_cites = [
        sum(1 for src in in_edges_set[i] if cluster_of[src] == cluster_of[i])
        for i in range(n)
    ]
    cross_cluster_cites = [in_cites[i] - intra_cluster_cites[i] for i in range(n)]

    cluster_members: dict[str, list[int]] = defaultdict(list)
    for i in range(n):
        cluster_members[cluster_of[i]].append(i)

    # Bibliographic coupling: fraction of item's outgoing refs shared with >=1 cluster peer.
    bib_coupling = [0.0] * n
    for cid, members in cluster_members.items():
        ref_freq: dict[str, int] = defaultdict(int)
        for idx in members:
            for ref in outgoing_refs[idx]:
                ref_freq[ref] += 1
        for idx in members:
            refs_u = outgoing_refs[idx]
            if refs_u:
                shared = sum(1 for r in refs_u if ref_freq[r] >= 2)
                bib_coupling[idx] = shared / len(refs_u)

    # Lane 1 signals: CiteRank, within-cluster RCR, LW subset percentile.
    citerank_raw = compute_citerank(
        n, out_edges, ages, tau_days=citerank_tau_days
    )
    citerank_for_rank = [
        citerank_raw[i] if in_cites[i] > 0 else 0.0 for i in range(n)
    ]

    cite_vel = [
        cited_by_count[i] / max(ages[i] / 30.0, 1.0) if cited_by_count[i] > 0 else 0.0
        for i in range(n)
    ]
    rcr = [0.0] * n
    for members in cluster_members.values():
        pos_vels = [cite_vel[i] for i in members if cite_vel[i] > 0.0]
        if pos_vels:
            cluster_mean = sum(pos_vels) / len(pos_vels)
            for i in members:
                if cite_vel[i] > 0.0:
                    rcr[i] = cite_vel[i] / cluster_mean

    lw_pct = lw_subset_percentiles(n, kinds, lw_scores, lw_comments)

    landmark_scores = [0.0] * n
    for members in cluster_members.values():
        rrf_cr = rrf_contributions(members, citerank_for_rank, item_ids, rrf_k=rrf_k)
        rrf_rcr = rrf_contributions(members, rcr, item_ids, rrf_k=rrf_k)
        rrf_lw = rrf_contributions(members, lw_pct, item_ids, rrf_k=rrf_k)
        for i in members:
            score = rrf_cr.get(i, 0.0) + rrf_rcr.get(i, 0.0) + rrf_lw.get(i, 0.0)
            if peer_reviewed_flags[i]:
                score += 0.25 / rrf_k
            landmark_scores[i] = score

    # Role Pass 1: select cluster landmarks subject to an objective endorsement floor.
    roles = ["unverified"] * n
    for members in cluster_members.values():
        k_top = min(3, max(1, len(members) // 5 + 1))
        cands = [
            i
            for i in members
            if (
                in_cites[i] >= 1
                or cited_by_count[i] >= 5
                or lw_scores[i] >= 30
                or lw_comments[i] >= 10
            )
        ]
        cands.sort(
            key=lambda i: (
                -landmark_scores[i],
                -in_cites[i],
                -cited_by_count[i],
                item_ids[i],
            )
        )
        for i in cands[:k_top]:
            roles[i] = "landmark"

    # Lane 2 signals: cites_landmark, bib_coupling, lw_engagement, has_code.
    cites_landmark_weighted = [0.0] * n
    cites_landmark_count = [0] * n
    lw_engagement = [0.0] * n
    for i in range(n):
        lm_w = 0
        lm_cnt = 0
        for dst in out_edges[i]:
            if roles[dst] == "landmark":
                lm_cnt += 1
                lm_w += 2 if cluster_of[dst] == cluster_of[i] else 1
        cites_landmark_weighted[i] = float(lm_w)
        cites_landmark_count[i] = lm_cnt
        if kinds[i] == "lesswrong" or lw_scores[i] > 0 or lw_comments[i] > 0:
            lw_engagement[i] = float(lw_scores[i] + 3 * lw_comments[i])

    challenger_scores = [0.0] * n
    for members in cluster_members.values():
        fresh_members = [i for i in members if is_fresh[i]]
        if not fresh_members:
            continue
        rrf_lm = rrf_contributions(
            fresh_members, cites_landmark_weighted, item_ids, rrf_k=rrf_k
        )
        rrf_bib = rrf_contributions(
            fresh_members, bib_coupling, item_ids, rrf_k=rrf_k
        )
        rrf_lw = rrf_contributions(
            fresh_members, lw_engagement, item_ids, rrf_k=rrf_k
        )
        for i in fresh_members:
            score = rrf_lm.get(i, 0.0) + rrf_bib.get(i, 0.0) + rrf_lw.get(i, 0.0)
            if code_urls_list[i]:
                score += 1.0 / (rrf_k + 1)
            challenger_scores[i] = score

    # Also score non-fresh, non-landmark items in their own isolated RRF pool (scaled by 0.85)
    # so strong older papers do not hit a 60-day challenger_score == 0 cliff.
    for members in cluster_members.values():
        non_fresh_non_lm = [
            i for i in members if not is_fresh[i] and roles[i] != "landmark"
        ]
        if not non_fresh_non_lm:
            continue
        rrf_lm_nf = rrf_contributions(
            non_fresh_non_lm, cites_landmark_weighted, item_ids, rrf_k=rrf_k
        )
        rrf_bib_nf = rrf_contributions(
            non_fresh_non_lm, bib_coupling, item_ids, rrf_k=rrf_k
        )
        rrf_lw_nf = rrf_contributions(
            non_fresh_non_lm, lw_engagement, item_ids, rrf_k=rrf_k
        )
        for i in non_fresh_non_lm:
            score = rrf_lm_nf.get(i, 0.0) + rrf_bib_nf.get(i, 0.0) + rrf_lw_nf.get(i, 0.0)
            if code_urls_list[i]:
                score += 1.0 / (rrf_k + 1)
            challenger_scores[i] = 0.85 * score

    # Role Pass 2: assign challenger / endorsed / unverified for remaining items.
    for i in range(n):
        if roles[i] == "landmark":
            continue
        if is_fresh[i]:
            roles[i] = "challenger"
        elif (
            cited_by_count[i] >= 1
            or in_cites[i] >= 1
            or peer_reviewed_flags[i]
            or bool(code_urls_list[i])
            or lw_scores[i] >= 10
            or lw_comments[i] >= 3
        ):
            roles[i] = "endorsed"
        else:
            roles[i] = "unverified"

    records: list[SalienceItemRecord] = []
    for i in range(n):
        role = roles[i]
        counts[role] += 1
        features = {
            "age_days": round(ages[i], 2),
            "is_new_in_snapshot": is_new_in_snapshot[i],
            "in_cites": in_cites[i],
            "intra_cluster_cites": intra_cluster_cites[i],
            "cross_cluster_cites": cross_cluster_cites[i],
            "cited_by_count": cited_by_count[i],
            "cite_velocity": round(cite_vel[i], 4),
            "rcr": round(rcr[i], 4),
            "citerank": round(citerank_raw[i], 8),
            "venue": venues[i],
            "is_preprint": preprint_flags[i],
            "has_peer_review": peer_reviewed_flags[i],
            "lw_score": lw_scores[i] if (kinds[i] == "lesswrong" or lw_scores[i] > 0) else None,
            "lw_comments": lw_comments[i] if (kinds[i] == "lesswrong" or lw_comments[i] > 0) else None,
            "lw_pct": round(lw_pct[i], 4),
            "has_code": bool(code_urls_list[i]),
            "code_count": len(code_urls_list[i]),
            "cites_landmark": cites_landmark_count[i],
            "cites_landmark_weighted": int(cites_landmark_weighted[i]),
            "bib_coupling": round(bib_coupling[i], 4),
        }
        records.append(
            SalienceItemRecord(
                item_id=item_ids[i],
                role=role,
                landmark_score=landmark_scores[i],
                challenger_score=challenger_scores[i],
                taste_score=taste_by_item.get(item_ids[i]),
                is_fresh=is_fresh[i],
                features=features,
            )
        )

    return SalienceComputation(records=records, counts=counts)
