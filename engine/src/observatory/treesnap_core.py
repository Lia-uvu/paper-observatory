from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo



def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _xml_attr(val: str) -> str:
    return (
        val.replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _clean_summary_tags(summary: str, topn: int) -> str:
    parts = [re.sub(r"\(\d+\)$", "", w).strip() for w in (summary or "").split()]
    cleaned = [p for p in parts if p][:topn]
    return "/".join(cleaned) or "(untagged)"


def _parse_json_dict(raw: str | None) -> dict[str, Any]:
    try:
        data = json.loads(raw or "{}")
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _fallback_features(endorsement_raw: str | None) -> dict[str, Any]:
    data = _parse_json_dict(endorsement_raw)
    code_urls = [str(u) for u in (data.get("code_urls") or []) if u]
    return {
        "in_cites": 0,
        "cited_by_count": int(data.get("cited_by_count") or 0),
        "venue": str(data.get("venue") or "").strip(),
        "has_peer_review": False,
        "lw_score": data.get("lw_score"),
        "lw_comments": data.get("lw_comments"),
        "has_code": bool(code_urls),
        "cites_landmark": 0,
    }


_VENUE_ABBREVS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^international conference on machine learning$|\bicml\b", re.IGNORECASE), "ICML"),
    (re.compile(r"\bneurips\b|neural information processing systems", re.IGNORECASE), "NeurIPS"),
    (re.compile(r"international conference on learning representations|\biclr\b", re.IGNORECASE), "ICLR"),
    (re.compile(r"findings of .*\bemnlp\b", re.IGNORECASE), "Findings EMNLP"),
    (re.compile(r"findings of .*\bacl\b", re.IGNORECASE), "Findings ACL"),
    (re.compile(r"transactions of the association for computational linguistics|\btacl\b", re.IGNORECASE), "TACL"),
    (re.compile(r"association for computational linguistics|\bacl\b", re.IGNORECASE), "ACL"),
    (re.compile(r"empirical methods in natural language processing|\bemnlp\b", re.IGNORECASE), "EMNLP"),
    (re.compile(r"\bnaacl\b", re.IGNORECASE), "NAACL"),
    (re.compile(r"transactions on machine learning research|\btmlr\b", re.IGNORECASE), "TMLR"),
    (re.compile(r"proceedings of machine learning research|\bpmlr\b", re.IGNORECASE), "PMLR"),
    (re.compile(r"journal of machine learning research|\bjmlr\b", re.IGNORECASE), "JMLR"),
    (re.compile(r"underline science inc\.?", re.IGNORECASE), "Underline"),
    (re.compile(r"\bsigkdd\b|\(kdd\)", re.IGNORECASE), "KDD"),
    (re.compile(r"\bcikm\b", re.IGNORECASE), "CIKM"),
    (re.compile(r"\baaai\b", re.IGNORECASE), "AAAI"),
    (re.compile(r"\bijcai\b", re.IGNORECASE), "IJCAI"),
    (re.compile(r"\bcvprw\b|computer vision and pattern recognition workshops", re.IGNORECASE), "CVPRW"),
    (re.compile(r"\bcvpr\b|computer vision and pattern recognition", re.IGNORECASE), "CVPR"),
    (re.compile(r"proceedings of the national academy of sciences|\bpnas\b", re.IGNORECASE), "PNAS"),
    (re.compile(r"ieee transactions on pattern analysis and machine intelligence", re.IGNORECASE), "IEEE TPAMI"),
    (re.compile(r"ieee transactions on neural networks and learning systems", re.IGNORECASE), "IEEE TNNLS"),
    (re.compile(r"fairness, accountability, and transparency|\bfacct\b", re.IGNORECASE), "FAccT"),
    (re.compile(r"^nature machine intelligence$", re.IGNORECASE), "Nature MI"),
    (re.compile(r"^nature communications$", re.IGNORECASE), "Nat. Comm."),
    (re.compile(r"^computational linguistics$", re.IGNORECASE), "CompLing"),
    (re.compile(r"uncertainty in artificial intelligence|\buai\b", re.IGNORECASE), "UAI"),
    (re.compile(r"artificial intelligence and statistics|\baistats\b", re.IGNORECASE), "AISTATS"),
)


_SURVEY_HEADLINE_RE = re.compile(
    r"\b(survey|scoping review|systematic review|literature review|comprehensive review|tutorial|journal club|a review of)\b",
    re.IGNORECASE,
)


def _is_survey_headline(headline: str) -> bool:
    return bool(_SURVEY_HEADLINE_RE.search(headline or ""))


def _short_venue(venue: str) -> str:
    cleaned = (venue or "").strip()
    if not cleaned:
        return ""
    for pat, short in _VENUE_ABBREVS:
        if pat.search(cleaned):
            return short
    return cleaned[:24]


def _taste_mult(card: dict[str, Any]) -> float:
    ts = card.get("taste_score")
    if ts is None:
        return 1.0
    return 0.4 + 1.2 * max(0.0, min(1.0, float(ts)))


def _effective_challenger(card: dict[str, Any]) -> float:
    base = float(card.get("challenger_score") or 0.0)
    ts = card.get("taste_score")
    if ts is not None and float(ts) >= 0.80 and base <= 0.0:
        base = 0.015
    return base * _taste_mult(card)


def _format_badge(card: dict[str, Any]) -> str:
    parts = [str(card.get("kind") or "paper")]
    feat = card["features"]
    in_cites = int(feat.get("in_cites") or 0)
    cited_by = int(feat.get("cited_by_count") or 0)
    lw_s = feat.get("lw_score")
    lw_c = feat.get("lw_comments")
    if in_cites > 0:
        parts.append(f"in:{in_cites}")
    if cited_by > 0:
        parts.append(f"cite:{cited_by}")
    if lw_s is not None or lw_c is not None:
        s = int(lw_s) if lw_s is not None else 0
        c = int(lw_c) if lw_c is not None else 0
        parts.append(f"lw:{s}/{c}c")
    if feat.get("has_code"):
        parts.append("code")
    cites_lm = int(feat.get("cites_landmark") or 0)
    if cites_lm > 0 and card.get("role") != "landmark":
        parts.append(f"lm:{cites_lm}")
    if card.get("taste_score") is not None:
        t_str = f"{float(card['taste_score']):.2f}".rstrip("0").rstrip(".")
        parts.append(f"t:{t_str}")
    if feat.get("has_peer_review") and feat.get("venue"):
        parts.append(_short_venue(str(feat["venue"])))
    return "|".join(parts)


def render_tree_report_pure(
    *,
    domain_id: str,
    timezone_name: str,
    since: datetime,
    until: datetime,
    snapshot_at: str,
    previous_snapshot_at: str | None,
    cluster_rows: list[dict[str, Any]],
    member_rows: list[dict[str, Any]],
    sal_by_id: dict[str, dict[str, Any]],
    baseline_ids: set[str] | None,
    ignored_ids: set[str],
    pinned_ids: set[str],
    settled_cache: list[dict[str, Any]],
    secondary_members: list[tuple[str, str]],
    item_links: list[tuple[str, str]],
) -> str:
    """Pure XML sparse-time-histogram panoramic domain tree renderer."""
    pinned_ids = set(pinned_ids)
    ignored_ids = set(ignored_ids) - pinned_ids

    clusters: dict[str, dict[str, Any]] = {}
    children: dict[str | None, list[str]] = defaultdict(list)
    for row in cluster_rows:
        cid = str(row["cluster_id"])
        pid = str(row["parent_cluster_id"]) if row["parent_cluster_id"] else None
        clusters[cid] = {
            "cluster_id": cid,
            "parent_cluster_id": pid,
            "level": int(row["level"]),
            "summary": str(row["summary"]),
        }
        children[pid].append(cid)
    direct_cards: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_item_ids: list[str] = []
    card_by_id: dict[str, dict[str, Any]] = {}
    ref_to_item_id: dict[str, str] = {}
    arxiv_to_item_id: dict[str, str] = {}
    for r in member_rows:
        iid = str(r["item_id"])
        all_item_ids.append(iid)
        ref_to_item_id[iid] = iid
        if iid.startswith("arxiv:"):
            arxiv_to_item_id[iid.split(":", 1)[1]] = iid
        if iid.startswith("lesswrong:"):
            ref_to_item_id.setdefault(f"lw:{iid.split(':', 1)[1]}", iid)
        meta = _parse_json_dict(r["metadata_json"])
        ax = meta.get("arxiv_id")
        if ax:
            arxiv_to_item_id.setdefault(str(ax), iid)
        oa = meta.get("openalex_id")
        if oa:
            ref_to_item_id.setdefault(f"openalex:{oa}", iid)
            ref_to_item_id.setdefault(f"oa:{oa}", iid)

        sal = sal_by_id.get(iid)
        if sal is not None:
            role = str(sal["role"])
            landmark_score = float(sal["landmark_score"])
            challenger_score = float(sal["challenger_score"])
            taste_score = sal["taste_score"]
            sal_fresh = bool(sal["is_fresh"])
            features = _parse_json_dict(sal["features_json"])
        else:
            role = "unverified"
            landmark_score = 0.0
            challenger_score = 0.0
            taste_score = None
            sal_fresh = False
            features = _fallback_features(r["endorsement_json"])

        card_obj = {
            "cluster_id": str(r["cluster_id"]),
            "item_id": iid,
            "kind": str(r["kind"]),
            "headline": str(r["headline"]),
            "tldr": str(r["tldr"] or "").strip(),
            "event_ts": str(r["event_ts"]),
            "role": role,
            "is_key": role == "landmark",
            "landmark_score": landmark_score,
            "challenger_score": challenger_score,
            "taste_score": taste_score,
            "sal_fresh": sal_fresh,
            "features": features,
        }
        card_by_id[iid] = card_obj
        direct_cards[str(r["cluster_id"])].append(card_obj)

    tz = ZoneInfo(timezone_name)
    until_utc = until.astimezone(timezone.utc)
    since_utc = since.astimezone(timezone.utc)

    def local_date(ts: str | None) -> str:
        if not ts:
            return "—"
        try:
            parsed = _parse_time(ts)
            return parsed.astimezone(tz).strftime("%Y-%m-%d")
        except ValueError:
            return ts[:10]

    def short_date(ts: str | None) -> str:
        d = local_date(ts)
        return "" if d == "—" else d[5:]

    def is_fresh_card(c: dict[str, Any]) -> bool:
        if baseline_ids is not None:
            return c["item_id"] not in baseline_ids
        ts = c.get("event_ts") or ""
        try:
            dt_val = _parse_time(ts)
            return since_utc <= dt_val < until_utc
        except ValueError:
            return False

    def age_days(ts: str | None) -> float:
        if not ts:
            return 180.0
        try:
            parsed = _parse_time(ts)
        except ValueError:
            return 180.0
        return max(0.0, (until_utc - parsed).total_seconds() / 86400.0)

    leaf_ignored_ratio: dict[str, float] = {
        cid: sum(1 for c in dcards if c["item_id"] in ignored_ids) / len(dcards)
        for cid, dcards in direct_cards.items()
        if dcards
    }

    def card_weight(c: dict[str, Any]) -> float:
        if c["is_key"]:
            base = 1.5
        elif c["role"] == "challenger" and c["challenger_score"] > 0.0:
            base = 1.2
        else:
            base = 1.0
        if c["item_id"] in ignored_ids:
            return base * 0.35
        leaf_ratio = leaf_ignored_ratio.get(c["cluster_id"], 0.0)
        if leaf_ratio > 0.0 and int(c["features"].get("cites_landmark") or 0) == 0:
            return base * (1.0 - 0.5 * leaf_ratio)
        return base

    sub_cards: dict[str, list[dict[str, Any]]] = {}

    def get_sub_cards(cid: str) -> list[dict[str, Any]]:
        if cid in sub_cards:
            return sub_cards[cid]
        seen: dict[str, dict[str, Any]] = {}
        for c in direct_cards.get(cid, ()):
            seen[c["item_id"]] = c
        for ch in children.get(cid, ()):
            for c in get_sub_cards(ch):
                seen[c["item_id"]] = c
        ordered = sorted(
            seen.values(), key=lambda x: ((x.get("event_ts") or ""), x["item_id"])
        )
        sub_cards[cid] = ordered
        return ordered

    for cid in clusters:
        get_sub_cards(cid)
    indexed_ids: set[str] = {
        str(x)
        for entry in settled_cache
        for x in (entry.get("item_ids") or [])
    }

    def _match_settled_card(cards: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not settled_cache or not cards:
            return None
        active_ids = sorted({c["item_id"] for c in cards})
        active_set = set(active_ids)
        fp = hashlib.sha256("\n".join(active_ids).encode("utf-8")).hexdigest()[:16]
        for entry in settled_cache:
            if entry.get("fingerprint") == fp:
                return entry
        best_entry: dict[str, Any] | None = None
        best_j = 0.0
        for entry in settled_cache:
            entry_ids = set(str(x) for x in (entry.get("item_ids") or []))
            if not entry_ids:
                continue
            union_sz = len(active_set | entry_ids)
            if union_sz == 0:
                continue
            j = len(active_set & entry_ids) / union_sz
            if j >= 0.85 and j > best_j:
                best_j = j
                best_entry = entry
        if best_entry is not None:
            return best_entry
        # Core-anchor fallback: survive Leiden boundary jitter without losing card identity.
        best_anchor_key: tuple[int, float] = (0, 0.0)
        for entry in settled_cache:
            entry_anchors = {str(x) for x in (entry.get("anchor_ids") or [])}
            if not entry_anchors:
                continue
            entry_ids = {str(x) for x in (entry.get("item_ids") or [])}
            anchor_hits = len(active_set & entry_anchors)
            needed = min(2, len(entry_anchors))
            if anchor_hits < needed:
                continue
            coverage = len(active_set & entry_ids) / max(len(active_set), 1)
            if coverage < 0.50:
                continue
            union_sz = len(active_set | entry_ids)
            j = (len(active_set & entry_ids) / union_sz) if union_sz else 0.0
            key = (anchor_hits, j)
            if key > best_anchor_key:
                best_anchor_key = key
                best_entry = entry
        return best_entry

    def score_node(cid: str) -> dict[str, Any] | None:
        cards = sub_cards.get(cid, [])
        if not cards:
            return None
        ages = [age_days(c.get("event_ts")) for c in cards]
        ws = [card_weight(c) for c in cards]
        key_cnt = sum(1 for c in cards if c["is_key"])
        fresh_cnt = sum(1 for c in cards if is_fresh_card(c))

        best_peak = 0.0
        best_peak_age = ages[-1]
        best_peak_date = local_date(cards[-1].get("event_ts"))
        for i, ai in enumerate(ages):
            dens = sum(
                ws[j] * math.exp(-abs(ai - ages[j]) / 7.0)
                for j in range(len(ages))
            )
            if dens > best_peak:
                best_peak = dens
                best_peak_age = ai
                best_peak_date = local_date(cards[i].get("event_ts"))

        act_w = sum(w * ((1.0 + a / 10.0) ** -0.45) for w, a in zip(ws, ages))
        peak_decayed = best_peak * ((1.0 + best_peak_age / 21.0) ** -0.35)
        burst = best_peak / max(sum(ws), 1e-6)
        ignored_cnt = sum(1 for c in cards if c["item_id"] in ignored_ids)
        ignored_ratio = ignored_cnt / len(cards)
        pinned_cnt = sum(1 for c in cards if c["item_id"] in pinned_ids)
        has_landmark_citer = any(
            is_fresh_card(c) and int(c["features"].get("cites_landmark") or 0) > 0
            for c in cards
        )
        active_cards = [c for c in cards if c["item_id"] not in ignored_ids]
        active_w = [card_weight(c) * _taste_mult(c) for c in active_cards]
        salience_mass = sum(active_w)
        avg_w = salience_mass / max(len(cards), 1)
        imprint = (avg_w + 1.4 * math.log1p(salience_mass) + 0.5 * fresh_cnt) * (
            1.0 - 0.75 * ignored_ratio
        )
        is_leaf = not any(sub_cards.get(ch) for ch in children.get(cid, ()))
        is_pinned = is_leaf and pinned_cnt > 0 and (
            pinned_cnt / len(cards) >= 0.3 or pinned_cnt >= 2
        )
        if is_leaf and settled_cache and active_cards:
            matched_sc = _match_settled_card(active_cards)
            uncovered_high_taste = sum(
                1
                for c in active_cards
                if c["item_id"] not in indexed_ids
                and (c["taste_score"] is None or float(c["taste_score"]) >= 0.70)
            )
            has_new_voice = matched_sc is not None and uncovered_high_taste > 0
        else:
            has_new_voice = False

        local_dates = [local_date(c.get("event_ts")) for c in cards if c.get("event_ts")]
        return {
            "cid": cid,
            "level": clusters[cid]["level"],
            "is_leaf": is_leaf,
            "n": len(cards),
            "keys": key_cnt,
            "fresh": fresh_cnt,
            "has_new_voice": has_new_voice,
            "ignored_cnt": ignored_cnt,
            "ignored_ratio": ignored_ratio,
            "pinned_cnt": pinned_cnt,
            "is_pinned": is_pinned,
            "is_ignored_fold": (
                is_leaf and not is_pinned and ignored_ratio >= 0.75 and not has_landmark_citer
            ),
            "peak": best_peak,
            "peak_date": best_peak_date,
            "peak_age": best_peak_age,
            "act_w": act_w,
            "latest_age": min(ages),
            "burst": burst,
            "score": imprint,
            "d0": local_dates[0] if local_dates else "—",
            "d1": local_dates[-1] if local_dates else "—",
        }

    stats: dict[str, dict[str, Any]] = {}
    for cid in clusters:
        st = score_node(cid)
        if st is not None:
            stats[cid] = st

    if not stats:
        return f"（{snapshot_at[:10]} 尚无可见聚类节点）\n"

    for cid, st in stats.items():
        if st["is_leaf"]:
            st["synergy"] = 1.0
            st["coburst_kids"] = 1
            continue
        kids = [ch for ch in children.get(cid, ()) if ch in stats]
        max_kp = max((stats[ch]["peak"] for ch in kids), default=1e-6)
        st["synergy"] = st["peak"] / max(max_kp, 1e-6)
        pa = st["peak_age"]
        contribs = []
        for ch in kids:
            dens = sum(
                card_weight(c) * math.exp(-abs(pa - age_days(c.get("event_ts"))) / 7.0)
                for c in sub_cards[ch]
            )
            contribs.append(dens)
        st["coburst_kids"] = sum(
            1 for d in contribs if d >= max(1.2, 0.15 * st["peak"])
        )

    def ancestors(cid: str) -> set[str]:
        out: set[str] = set()
        cur = clusters[cid]["parent_cluster_id"]
        while cur:
            out.add(cur)
            cur = clusters[cur]["parent_cluster_id"]
        return out

    def descendants(cid: str) -> set[str]:
        out: set[str] = set()
        stack = list(children.get(cid, ()))
        while stack:
            x = stack.pop()
            out.add(x)
            stack.extend(children.get(x, ()))
        return out

    pool = [
        s
        for s in stats.values()
        if s["is_leaf"]
        or (
            clusters[s["cid"]]["parent_cluster_id"] is not None
            and s["coburst_kids"] >= 2
            and s["synergy"] >= 1.35
            and s["burst"] >= 0.12
        )
    ]
    pool.sort(key=lambda s: (-s["score"], s["cid"]))

    units: list[dict[str, Any]] = []
    blocked: set[str] = set()
    for s in pool:
        cid = s["cid"]
        if cid in blocked:
            continue
        units.append(s)
        blocked.add(cid)
        blocked.update(ancestors(cid))
        blocked.update(descendants(cid))

    n_u = len(units)
    strong_n = min(n_u, max(14, min(28, round(n_u * 0.14))))
    mid_n = min(n_u - strong_n, max(16, min(32, round(n_u * 0.16))))
    unit_tier: dict[str, str] = {}
    for idx, u in enumerate(units):
        if u["is_ignored_fold"]:
            unit_tier[u["cid"]] = "ignored"
        elif u["is_pinned"]:
            unit_tier[u["cid"]] = "strong"
        elif idx < strong_n:
            unit_tier[u["cid"]] = "strong"
        elif idx < strong_n + mid_n or u["fresh"] > 0 or u["has_new_voice"]:
            unit_tier[u["cid"]] = "mid"
        else:
            unit_tier[u["cid"]] = "settled"

    all_cards = [c for cards in direct_cards.values() for c in cards]
    years = {
        ld[:4]
        for c in all_cards
        for ld in (local_date(c.get("event_ts")),)
        if len(ld) >= 4 and ld != "—"
    }
    multi_year = len(years) > 1
    all_months = sorted(
        {
            ld[:7]
            for c in all_cards
            for ld in (local_date(c.get("event_ts")),)
            if len(ld) >= 7 and ld != "—"
        }
    )
    span_str = f"{all_months[0]}..{all_months[-1]}" if all_months else "—"

    def format_hist(cards: list[dict[str, Any]]) -> str:
        counts: Counter[str] = Counter()
        for c in cards:
            ld = local_date(c.get("event_ts"))
            if len(ld) >= 7 and ld != "—":
                counts[ld[:7]] += 1
        if not counts:
            return ""
        return ",".join(
            f"{ym[2:] if multi_year else ym[5:]}:{counts[ym]}"
            for ym in sorted(counts)
        )

    def node_attrs(cid: str, *, merged: int | None = None) -> str:
        st = stats[cid]
        cards = sub_cards[cid]
        parts = [f'id="{_xml_attr(cid)}"', f'n="{st["n"]}"']
        hist = format_hist(cards)
        if hist:
            parts.append(f'hist="{hist}"')
        if st["fresh"]:
            parts.append(f'new="{st["fresh"]}"')
        if st.get("is_pinned"):
            parts.append('pinned="1"')
        if merged is not None:
            parts.append(f'merged="{merged}"')
        parts.append(f'tags="{_xml_attr(_clean_summary_tags(clusters[cid]["summary"], 4))}"')
        return " ".join(parts)

    def _summary_line(tag_name: str, cluster_ids: list[str], indent: str) -> str:
        total_cards = sum(stats[c]["n"] for c in cluster_ids)
        parts = [
            f"{c}({format_hist(sub_cards[c]) or stats[c]['d1']}){_clean_summary_tags(clusters[c]['summary'], 2)}"
            for c in cluster_ids[:8]
        ]
        if len(cluster_ids) > 8:
            parts.append(f"+{len(cluster_ids) - 8} more")
        return f'{indent}<{tag_name} n="{total_cards}" items="{_xml_attr("; ".join(parts))}"/>'

    def _active_cards(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
        active = [c for c in cards if c["item_id"] not in ignored_ids]
        return active if active else list(cards)

    def _pick_rep_card(
        cards: list[dict[str, Any]],
        *,
        exclude_ids: set[str] | None = None,
        prefer_challenger: bool = False,
    ) -> dict[str, Any] | None:
        if not cards:
            return None
        base_pool = _active_cards(cards)
        pool = [c for c in base_pool if not exclude_ids or c["item_id"] not in exclude_ids]
        if not pool:
            return None if exclude_ids else base_pool
        if prefer_challenger:
            return max(
                pool,
                key=lambda c: (
                    0 if _is_survey_headline(c["headline"]) else 1,
                    _effective_challenger(c),
                    1 if c["is_key"] else 0,
                    c["landmark_score"] * _taste_mult(c),
                    c.get("event_ts") or "",
                    c["item_id"],
                ),
            )
        return max(
            pool,
            key=lambda c: (
                0 if _is_survey_headline(c["headline"]) else 1,
                1 if c["is_key"] else 0,
                c["landmark_score"] * _taste_mult(c),
                _effective_challenger(c) if is_fresh_card(c) else 0.0,
                c.get("event_ts") or "",
                c["item_id"],
            ),
        )

    def settled_block(settled_ids: list[str], indent: str) -> list[str]:
        total_cards = sum(stats[c]["n"] for c in settled_ids)
        parts = [
            f"{c}({format_hist(sub_cards[c]) or stats[c]['d1']}){_clean_summary_tags(clusters[c]['summary'], 2)}"
            for c in settled_ids[:8]
        ]
        if len(settled_ids) > 8:
            parts.append(f"+{len(settled_ids) - 8} more")
        out = [f'{indent}<settled n="{total_cards}" items="{_xml_attr("; ".join(parts))}">']
        for c in settled_ids:
            active_c = _active_cards(sub_cards[c])
            matched = _match_settled_card(active_c)
            summary = str((matched or {}).get("summary") or "").strip()
            rep = _pick_rep_card(sub_cards[c])
            rep2 = (
                _pick_rep_card(
                    sub_cards[c],
                    exclude_ids={rep["item_id"]},
                    prefer_challenger=True,
                )
                if (rep is not None and stats[c]["n"] >= 12)
                else None
            )
            if summary:
                hist_c = format_hist(sub_cards[c]) or stats[c]["d1"]
                tags_c = _clean_summary_tags(clusters[c]["summary"], 3)
                out.append(
                    f'{indent}  <card id="{_xml_attr(c)}" n="{stats[c]["n"]}" hist="{_xml_attr(hist_c)}" tags="{_xml_attr(tags_c)}">'
                )
                out.append(f"{indent}    summary: {summary}")
                if rep is not None:
                    out.append(
                        f"{indent}    · [{_format_badge(rep)}] {rep['headline']} ({rep['item_id']})"
                    )
                if rep2 is not None:
                    mark2 = "✦" if is_fresh_card(rep2) else "◆"
                    out.append(
                        f"{indent}    {mark2} [{_format_badge(rep2)}] {rep2['headline']} ({rep2['item_id']})"
                    )
                out.append(f"{indent}  </card>")
            else:
                if rep is not None:
                    badge = _format_badge(rep)
                    out.append(
                        f"{indent}  · {c}(n={stats[c]['n']}) [{badge}] {rep['headline']} ({rep['item_id']})"
                    )
                if rep2 is not None:
                    badge2 = _format_badge(rep2)
                    mark2 = "✦" if is_fresh_card(rep2) else "◆"
                    out.append(
                        f"{indent}  {mark2} {c}(n={stats[c]['n']}) [{badge2}] {rep2['headline']} ({rep2['item_id']})"
                    )
        out.append(f"{indent}</settled>")
        return out

    def ignored_line(ignored_cids: list[str], indent: str) -> str:
        return _summary_line("ignored", ignored_cids, indent)

    def fmt_card_line(c: dict[str, Any], mark: str, dstr: str) -> str:
        badge = _format_badge(c)
        headline = c["headline"]
        tldr = c["tldr"]
        disp = f"{headline} — {tldr}" if tldr else headline
        return f"{mark} {dstr}[{badge}] {disp} ({c['item_id']})"

    def _card_display_sort_key(c: dict[str, Any]) -> tuple[int, float, str, str]:
        if c["is_key"]:
            return (0, -c["landmark_score"], c.get("event_ts") or "", c["item_id"])
        if c["role"] == "challenger" or is_fresh_card(c):
            return (1, -c["challenger_score"], c.get("event_ts") or "", c["item_id"])
        return (2, -c["landmark_score"], c.get("event_ts") or "", c["item_id"])

    def fmt_leaf_crisp(cid: str, indent: str) -> list[str]:
        cards = _active_cards(sub_cards[cid])
        latest_id = cards[-1]["item_id"]
        key_cards = [c for c in cards if c["is_key"]]
        sorted_keys = sorted(
            key_cards,
            key=lambda x: (
                0 if _is_survey_headline(x["headline"]) else 1,
                x["landmark_score"] * _taste_mult(x),
                x.get("event_ts") or "",
                x["item_id"],
            ),
            reverse=True,
        )
        picked_keys: list[dict[str, Any]] = []
        picked_key_ids: set[str] = set()
        survey_count = 0
        for c in sorted_keys:
            if len(picked_keys) >= 4:
                break
            is_srv = _is_survey_headline(c["headline"])
            if is_srv and survey_count >= 1:
                continue
            picked_keys.append(c)
            picked_key_ids.add(c["item_id"])
            if is_srv:
                survey_count += 1

        # If capping surveys left anchor slots open, fill from non-survey cards before surveys.
        target_anchors = min(4, len(cards))
        if len(picked_keys) < target_anchors:
            non_survey_fill = [
                c
                for c in cards
                if c["item_id"] not in picked_key_ids
                and not _is_survey_headline(c["headline"])
                and c["item_id"] != latest_id
                and not is_fresh_card(c)
            ]
            non_survey_fill.sort(
                key=lambda x: (
                    max(x["landmark_score"] * _taste_mult(x), _effective_challenger(x)),
                    x.get("event_ts") or "",
                    x["item_id"],
                ),
                reverse=True,
            )
            for c in non_survey_fill:
                if len(picked_keys) >= target_anchors:
                    break
                picked_keys.append(c)
                picked_key_ids.add(c["item_id"])

        if len(picked_keys) < target_anchors:
            for c in sorted_keys:
                if len(picked_keys) >= target_anchors:
                    break
                if c["item_id"] not in picked_key_ids:
                    picked_keys.append(c)
                    picked_key_ids.add(c["item_id"])

        visible: list[dict[str, Any]] = []
        seen_vis: set[str] = set()
        for c in cards:
            cid_c = c["item_id"]
            is_fresh = is_fresh_card(c)
            if (
                len(cards) <= 3
                or cid_c in picked_key_ids
                or cid_c == latest_id
                or is_fresh
            ):
                visible.append(c)
                seen_vis.add(cid_c)

        crisp_challenger_ids: set[str] = set()
        if len(cards) >= 6:
            chal_cands = [
                c
                for c in cards
                if c["item_id"] not in seen_vis
                and not is_fresh_card(c)
                and (
                    c["challenger_score"] > 0.0
                    or (c.get("taste_score") is not None and float(c["taste_score"]) >= 0.80)
                )
            ]
            chal_cands.sort(
                key=lambda c: (
                    0 if _is_survey_headline(c["headline"]) else 1,
                    _effective_challenger(c),
                    c.get("event_ts") or "",
                    c["item_id"],
                ),
                reverse=True,
            )
            if chal_cands:
                top_chal = chal_cands[0]
                visible.append(top_chal)
                seen_vis.add(top_chal["item_id"])
                crisp_challenger_ids.add(top_chal["item_id"])

        visible.sort(key=_card_display_sort_key)

        out = [f"{indent}<leaf {node_attrs(cid)}>"]
        for c in visible:
            d = short_date(c.get("event_ts"))
            if c["is_key"]:
                mark = "★"
            elif c["item_id"] in crisp_challenger_ids and not is_fresh_card(c):
                mark = "◆"
            elif is_fresh_card(c):
                mark = "✦"
            else:
                mark = "·"
            dstr = f"{d} " if d else ""
            out.append(f"{indent}  {fmt_card_line(c, mark, dstr)}")
        out.append(f"{indent}</leaf>")
        return out

    def recency_key(cid: str) -> tuple[str, float, str]:
        d1 = stats[cid]["d1"]
        return (d1 if d1 != "—" else "", stats[cid]["score"], cid)

    def fmt_unit_block(cid: str, tier: str, indent: str) -> list[str]:
        st = stats[cid]
        cards = sub_cards[cid]

        desc_leaves = [d for d in descendants(cid) if d in stats and stats[d]["is_leaf"]]
        desc_leaves.sort(key=lambda d: (-stats[d]["score"], d))

        has_pinned_desc = not st["is_leaf"] and any(
            stats[d]["is_pinned"] for d in desc_leaves
        )
        if not st["is_leaf"] and (
            has_pinned_desc
            or (tier == "strong" and (st["fresh"] >= 2 or st["n"] >= 50))
        ):
            def leaf_zoom_key(d: str) -> tuple[bool, float, str]:
                ls = stats[d]
                is_active_leaf = ls["is_pinned"] or ls["fresh"] > 0 or ls["has_new_voice"]
                return (not is_active_leaf, -ls["score"], d)

            substantive = [
                d for d in desc_leaves
                if not stats[d]["is_ignored_fold"]
                and (
                    stats[d]["is_pinned"]
                    or stats[d]["n"] >= 4
                    or stats[d]["fresh"] > 0
                    or stats[d]["keys"] > 0
                )
            ]
            non_ignored_leaves = [d for d in desc_leaves if not stats[d]["is_ignored_fold"]]
            pool_leaves = substantive or non_ignored_leaves
            zoom_candidates = sorted(pool_leaves, key=leaf_zoom_key)
            pinned_leaves = [d for d in desc_leaves if stats[d]["is_pinned"]]
            fresh_leaves = [d for d in zoom_candidates if stats[d]["fresh"] > 0]
            hot_leaves = list(dict.fromkeys([*pinned_leaves, *fresh_leaves, *zoom_candidates[:4]]))
            hot_leaves.sort(key=recency_key, reverse=True)
            hot_set = set(hot_leaves)
            quiet_leaves = [
                d for d in desc_leaves if d not in hot_set and not stats[d]["is_ignored_fold"]
            ]
            ignored_leaves = [d for d in desc_leaves if stats[d]["is_ignored_fold"]]
            out = [f"{indent}<group {node_attrs(cid)}>"]
            for dl in hot_leaves:
                out.extend(fmt_leaf_crisp(dl, indent + "  "))
            if quiet_leaves:
                out.extend(settled_block(quiet_leaves, indent + "  "))
            if ignored_leaves:
                out.append(ignored_line(ignored_leaves, indent + "  "))
            out.append(f"{indent}</group>")
            return out

        if (
            tier == "strong"
            and st["is_leaf"]
            and (st["fresh"] > 0 or st["is_pinned"])
            and (st["n"] >= 4 or st["fresh"] > 0 or st["keys"] > 0)
        ):
            return fmt_leaf_crisp(cid, indent)

        if tier == "strong":
            max_keys = 3
            show_latest = st["fresh"] > 0 or st["has_new_voice"]
        else:
            max_keys = 2
            show_latest = st["fresh"] > 0 or st["has_new_voice"]

        ignored_desc_leaves = (
            [d for d in desc_leaves if stats[d]["is_ignored_fold"]]
            if not st["is_leaf"]
            else []
        )
        active_desc_leaves = (
            [d for d in desc_leaves if not stats[d]["is_ignored_fold"]]
            if not st["is_leaf"]
            else []
        )
        ignored_leaf_set = set(ignored_desc_leaves)
        visible_pool = [
            c
            for c in cards
            if c["cluster_id"] not in ignored_leaf_set and c["item_id"] not in ignored_ids
        ]
        if not visible_pool:
            visible_pool = (
                [c for c in cards if c["cluster_id"] not in ignored_leaf_set]
                if ignored_leaf_set
                else list(cards)
            )
        if not visible_pool:
            visible_pool = list(cards)

        if st["is_leaf"]:
            if len(visible_pool) >= 20:
                max_keys = max(max_keys, 4)
            elif len(visible_pool) >= 12:
                max_keys = max(max_keys, 3)

        merged_cnt = len(desc_leaves) if not st["is_leaf"] else None
        out = [f"{indent}<leaf {node_attrs(cid, merged=merged_cnt)}>"]

        key_cands = [c for c in visible_pool if c["is_key"]] or list(visible_pool)

        def anchor_rank(c: dict[str, Any]) -> tuple[int, float, str]:
            non_survey = 0 if _is_survey_headline(c["headline"]) else 1
            return (
                non_survey,
                c["landmark_score"] * _taste_mult(c),
                c["item_id"],
            )

        key_cands.sort(key=anchor_rank, reverse=True)
        picked_anchors: list[dict[str, Any]] = []
        used_subleaves: set[str] = set()
        survey_count = 0
        for c in key_cands:
            if len(picked_anchors) >= max_keys:
                break
            is_srv = _is_survey_headline(c["headline"])
            if is_srv and survey_count >= 1:
                continue
            if (
                not st["is_leaf"]
                and c["cluster_id"] in used_subleaves
                and len(key_cands) > max_keys
            ):
                continue
            picked_anchors.append(c)
            used_subleaves.add(c["cluster_id"])
            if is_srv:
                survey_count += 1
        for c in key_cands:
            if len(picked_anchors) >= max_keys:
                break
            if c in picked_anchors:
                continue
            is_srv = _is_survey_headline(c["headline"])
            if is_srv and survey_count >= 1:
                continue
            picked_anchors.append(c)
            if is_srv:
                survey_count += 1
        if len(picked_anchors) < max_keys and survey_count >= 1:
            non_survey_pool = [
                c
                for c in visible_pool
                if c not in picked_anchors and not _is_survey_headline(c["headline"])
            ]
            non_survey_pool.sort(
                key=lambda c: (
                    max(c["landmark_score"] * _taste_mult(c), _effective_challenger(c)),
                    c.get("event_ts") or "",
                    c["item_id"],
                ),
                reverse=True,
            )
            for c in non_survey_pool:
                if len(picked_anchors) >= max_keys:
                    break
                picked_anchors.append(c)
        for c in key_cands:
            if len(picked_anchors) >= max_keys:
                break
            if c not in picked_anchors:
                picked_anchors.append(c)
        picked_anchors.sort(key=lambda c: (-c["landmark_score"], (c.get("event_ts") or ""), c["item_id"]))

        anchor_ids = {c["item_id"] for c in picked_anchors}
        latest = visible_pool[-1]
        show_latest_card = show_latest and latest["item_id"] not in anchor_ids
        latest_id = latest["item_id"] if show_latest_card else None

        display_cards: list[dict[str, Any]] = list(picked_anchors)
        seen_display = set(anchor_ids)
        if show_latest_card:
            display_cards.append(latest)
            seen_display.add(latest["item_id"])

        challenger_ids: set[str] = set()
        if len(visible_pool) >= 6:
            max_challengers = 2 if (st["is_leaf"] and len(visible_pool) >= 18) else 1
            chal_cands = [
                c
                for c in visible_pool
                if c["item_id"] not in seen_display
                and not is_fresh_card(c)
                and (
                    c["challenger_score"] > 0.0
                    or (c.get("taste_score") is not None and float(c["taste_score"]) >= 0.80)
                )
            ]
            chal_cands.sort(
                key=lambda c: (
                    0 if _is_survey_headline(c["headline"]) else 1,
                    _effective_challenger(c),
                    c.get("event_ts") or "",
                    c["item_id"],
                ),
                reverse=True,
            )
            for c in chal_cands[:max_challengers]:
                display_cards.append(c)
                seen_display.add(c["item_id"])
                challenger_ids.add(c["item_id"])

        fresh_extras = [
            c
            for c in visible_pool
            if c["item_id"] not in seen_display and is_fresh_card(c)
        ]
        fresh_extras.sort(key=lambda c: (-c["challenger_score"], (c.get("event_ts") or ""), c["item_id"]))
        for c in fresh_extras:
            display_cards.append(c)
            seen_display.add(c["item_id"])

        for c in display_cards:
            cid_c = c["item_id"]
            if cid_c in anchor_ids:
                ld = local_date(c.get("event_ts"))
                if ld == "—":
                    dstr = ""
                elif not is_fresh_card(c):
                    dstr = f"{ld[:7]} "
                else:
                    dstr = f"{ld[5:]} "
                out.append(f"{indent}  {fmt_card_line(c, '★', dstr)}")
            else:
                ld = short_date(c.get("event_ts"))
                dstr = f"{ld} " if ld else ""
                if cid_c in challenger_ids:
                    mark = "◆"
                elif cid_c == latest_id and not is_fresh_card(c):
                    mark = "→"
                else:
                    mark = "✦"
                out.append(f"{indent}  {fmt_card_line(c, mark, dstr)}")

        if not st["is_leaf"] and active_desc_leaves:
            ranked_desc = sorted(
                active_desc_leaves,
                key=lambda d: (-stats[d]["score"], d),
            )
            for d in ranked_desc[:8]:
                rep = _pick_rep_card(sub_cards[d], exclude_ids=seen_display)
                hist_d = format_hist(sub_cards[d]) or stats[d]["d1"]
                if rep is not None:
                    badge = _format_badge(rep)
                    out.append(
                        f"{indent}  sub: {d}(n={stats[d]['n']}|{hist_d}) [{badge}] {rep['headline']} ({rep['item_id']})"
                    )
                else:
                    out.append(
                        f"{indent}  sub: {d}(n={stats[d]['n']}|{hist_d}){_clean_summary_tags(clusters[d]['summary'], 2)}"
                    )
            if len(ranked_desc) > 8:
                rem = ranked_desc[8:]
                rem_items = sum(stats[d]["n"] for d in rem)
                out.append(f"{indent}  sub: +{len(rem)} more ({rem_items} items)")

        if ignored_desc_leaves:
            out.append(ignored_line(ignored_desc_leaves, indent + "  "))

        out.append(f"{indent}</leaf>")
        return out

    active_unit_ids = {cid for cid, t in unit_tier.items() if t not in ("settled", "ignored")}
    has_active_cache: dict[str, bool] = {}

    def has_active(cid: str) -> bool:
        if cid in has_active_cache:
            return has_active_cache[cid]
        res = (cid in active_unit_ids) or any(
            has_active(ch) for ch in children.get(cid, ()) if ch in stats
        )
        has_active_cache[cid] = res
        return res

    all_ignored_cache: dict[str, bool] = {}

    def is_all_ignored(cid: str) -> bool:
        if cid in all_ignored_cache:
            return all_ignored_cache[cid]
        if cid in unit_tier:
            res = unit_tier[cid] == "ignored"
        else:
            kids = [ch for ch in children.get(cid, ()) if ch in stats]
            res = bool(kids) and all(is_all_ignored(ch) for ch in kids)
        all_ignored_cache[cid] = res
        return res

    seen_fresh_ids = {
        c["item_id"]
        for cards in sub_cards.values()
        for c in cards
        if is_fresh_card(c)
    }
    total_fresh = len(seen_fresh_ids)

    root_attrs = [
        f'domain="{_xml_attr(domain_id)}"',
        f'snapshot="{_xml_attr(snapshot_at[:10])}"',
        f'span="{_xml_attr(span_str)}"',
        f'total="{len(all_item_ids)}"',
    ]
    if previous_snapshot_at:
        root_attrs.append(f'since="{_xml_attr(previous_snapshot_at[:10])}"')
        root_attrs.append(f'since_new="{total_fresh}"')
    else:
        root_attrs.append(f'new="{total_fresh}"')
    lines = [f'<domain_tree {" ".join(root_attrs)}>']

    def walk(cid: str, depth: int) -> None:
        if cid not in stats:
            return
        indent = "  " * (depth + 1)
        if cid in unit_tier:
            t = unit_tier[cid]
            if t == "ignored" and depth == 0:
                lines.append(ignored_line([cid], indent))
            elif t not in ("settled", "ignored"):
                lines.extend(fmt_unit_block(cid, t, indent))
            return

        ch_list = [ch for ch in children.get(cid, ()) if ch in stats]
        active_ch = [ch for ch in ch_list if has_active(ch)]
        inactive_ch = [ch for ch in ch_list if not has_active(ch)]
        ignored_ch = [ch for ch in inactive_ch if is_all_ignored(ch)]
        settled_ch = [ch for ch in inactive_ch if not is_all_ignored(ch)]

        if depth > 0 and len(active_ch) == 1 and not inactive_ch:
            walk(active_ch[0], depth)
            return

        if depth > 0 and not has_active(cid):
            return

        if depth == 0 and not active_ch and ignored_ch and not settled_ch:
            lines.append(ignored_line(ignored_ch, indent))
            return

        tag_name = "topic" if depth == 0 else "group"
        lines.append(f"{indent}<{tag_name} {node_attrs(cid)}>")

        active_ch.sort(key=recency_key, reverse=True)
        for ch in active_ch:
            walk(ch, depth + 1)
        if settled_ch:
            settled_ch.sort(key=lambda ch: (-stats[ch]["score"], ch))
            lines.extend(settled_block(settled_ch, indent + "  "))
        if ignored_ch:
            ignored_ch.sort(key=lambda ch: (-stats[ch]["score"], ch))
            lines.append(ignored_line(ignored_ch, indent + "  "))

        lines.append(f"{indent}</{tag_name}>")

    roots = [r for r in children.get(None, ()) if r in stats]
    roots.sort(key=lambda r: (-stats[r]["score"], r))
    for r in roots:
        walk(r, 0)

    # Cross-topic bridges radar: secondary memberships + cross-topic citations.
    root_of: dict[str, str] = {}
    for cid in clusters:
        cur = cid
        seen_walk: set[str] = set()
        while clusters[cur]["parent_cluster_id"] and cur not in seen_walk:
            seen_walk.add(cur)
            cur = str(clusters[cur]["parent_cluster_id"])
        root_of[cid] = cur

    primary_topic: dict[str, str] = {
        iid: root_of[c["cluster_id"]]
        for iid, c in card_by_id.items()
        if c["cluster_id"] in root_of
    }
    secondary_pair_counts: Counter[tuple[str, str]] = Counter()
    secondary_cross_topics: dict[str, set[str]] = defaultdict(set)
    for iid, scid in secondary_members:
        pt = primary_topic.get(iid)
        st_topic = root_of.get(scid)
        if pt and st_topic and pt != st_topic:
            pair = (pt, st_topic) if pt < st_topic else (st_topic, pt)
            secondary_pair_counts[pair] += 1
            secondary_cross_topics[iid].add(st_topic)

    cross_cite_pair_counts: Counter[tuple[str, str]] = Counter()
    cross_topic_in_cites: Counter[str] = Counter()
    citing_other_topics: dict[str, set[str]] = defaultdict(set)
    cited_other_topics: dict[str, set[str]] = defaultdict(set)
    seen_cite_edges: set[tuple[str, str]] = set()
    for src_id, dst_ref in item_links:
        dst_id = ref_to_item_id.get(dst_ref)
        if dst_id is None and dst_ref.startswith("arxiv:"):
            dst_id = arxiv_to_item_id.get(dst_ref.split(":", 1)[1])
        if dst_id is None or dst_id == src_id:
            continue
        if (src_id, dst_id) in seen_cite_edges:
            continue
        seen_cite_edges.add((src_id, dst_id))
        tsrc = primary_topic.get(src_id)
        tdst = primary_topic.get(dst_id)
        if tsrc and tdst and tsrc != tdst:
            pair = (tsrc, tdst) if tsrc < tdst else (tdst, tsrc)
            cross_cite_pair_counts[pair] += 1
            cross_topic_in_cites[dst_id] += 1
            citing_other_topics[dst_id].add(tsrc)
            cited_other_topics[src_id].add(tdst)

    all_pairs = set(secondary_pair_counts) | set(cross_cite_pair_counts)
    top_channels = sorted(
        all_pairs,
        key=lambda p: (-(secondary_pair_counts[p] + cross_cite_pair_counts[p]), p[0], p[1]),
    )[:5]

    bridge_cands = [
        iid
        for iid in all_item_ids
        if secondary_cross_topics.get(iid) or cross_topic_in_cites.get(iid, 0) >= 1
    ]

    def _bridge_rank(iid: str) -> tuple[int, int, float, str]:
        pt = primary_topic.get(iid)
        touched = set(secondary_cross_topics.get(iid, ())) | set(citing_other_topics.get(iid, ()))
        if pt:
            touched.add(pt)
        return (
            len(touched),
            cross_topic_in_cites.get(iid, 0) + len(secondary_cross_topics.get(iid, ())),
            card_by_id[iid]["landmark_score"],
            iid,
        )

    bridge_cands.sort(key=_bridge_rank, reverse=True)
    top_bridges = bridge_cands[:10]

    if top_channels or top_bridges:
        lines.append("  <bridges>")
        for ta, tb in top_channels:
            sec_c = secondary_pair_counts[(ta, tb)]
            xc_c = cross_cite_pair_counts[(ta, tb)]
            tags_a = _clean_summary_tags(clusters[ta]["summary"], 2)
            tags_b = _clean_summary_tags(clusters[tb]["summary"], 2)
            lines.append(
                f'    <channel topics="{_xml_attr(ta)}+{_xml_attr(tb)}" '
                f'secondary="{sec_c}" xcite="{xc_c}" '
                f'tags="{_xml_attr(tags_a)} &lt;-&gt; {_xml_attr(tags_b)}"/>'
            )
        for iid in top_bridges:
            pt = primary_topic.get(iid, "")
            others = sorted(
                (set(secondary_cross_topics.get(iid, ())) | set(citing_other_topics.get(iid, ())) | set(cited_other_topics.get(iid, ())))
                - {pt}
            )
            ordered_topics = [pt, *others] if pt else others
            cobj = card_by_id[iid]
            badge = _format_badge(cobj)
            xc = cross_topic_in_cites.get(iid, 0)
            lines.append(
                f'    <bridge topics="{_xml_attr("+".join(ordered_topics))}" xcite="{xc}">'
                f'[{badge}] {cobj["headline"]} ({iid})</bridge>'
            )
        lines.append("  </bridges>")

    lines.append("</domain_tree>")
    return "\n".join(lines) + "\n"
