from __future__ import annotations

import json
import math
import random
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from statistics import mean, pstdev
from typing import Any

import numpy as np

from .config import DomainConfig, InstanceConfig
from .embedding import EmbeddingProvider, cached_embeddings


_LABEL_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "into", "using",
    "based", "models", "model", "language", "large", "llm", "llms", "neural",
    "network", "networks", "deep", "machine", "learning", "artificial", "intelligence",
    "via", "toward", "towards", "beyond", "across", "how", "what", "when", "where",
    "which", "their", "these", "those", "have", "has", "can", "also", "more", "than",
    "such", "both", "between", "study", "analysis", "approach", "method", "methods",
    "paper", "work", "show", "find", "demonstrate", "propose", "understanding",
    "exploring", "investigating", "evaluating", "survey", "overview", "framework",
    "interpretability", "interpretable", "explainable", "mechanistic",
    "transformer", "transformers", "lesswrong", "interpretability-ml-and-ai",
    "oa-mech-interp", "oa-sae", "oa-steering", "oa-causal-circuits", "lw-interp",
}


@dataclass(frozen=True)
class TreeBuildResult:
    domain_id: str
    snapshot_at: str
    items: int
    edges: int
    clusters: int
    leaves: int
    primary: int
    secondary: int


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def load_domain_items(
    conn: sqlite3.Connection,
    instance: InstanceConfig,
    domain_id: str,
    cutoff: str,
) -> list[sqlite3.Row]:
    """Cards visible to a domain tree at cutoff; excluded cards never enter the tree."""
    event_field = instance.event_time_field
    return conn.execute(
        f"""
        SELECT i.item_id, i.headline, i.content, i.published_at, i.updated_at, i.metadata_json
        FROM domain_items di
        JOIN items i ON i.item_id = di.item_id
        WHERE di.domain_id = ? AND di.status != 'excluded' AND i.{event_field} < ?
        ORDER BY i.item_id
        """,
        (domain_id, cutoff),
    ).fetchall()


def _centered_cosine_matrix(vectors: list[list[float]]) -> np.ndarray:
    if not vectors:
        return np.zeros((0, 0), dtype=np.float32)
    width = len(vectors[0])
    if any(len(vector) != width for vector in vectors):
        raise RuntimeError("embedding dimensions do not match")
    mat = np.asarray(vectors, dtype=np.float32)
    mat = mat - mat.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.clip(norms, 1e-12, None)
    return mat @ mat.T


def _resolve_link_targets(rows: list[sqlite3.Row]) -> tuple[dict[str, int], dict[str, int]]:
    id_to_idx: dict[str, int] = {}
    arxiv_to_idx: dict[str, int] = {}
    for idx, row in enumerate(rows):
        item_id = str(row["item_id"])
        id_to_idx[item_id] = idx
        if item_id.startswith("arxiv:"):
            arxiv_to_idx[item_id.split(":", 1)[1]] = idx
        if item_id.startswith("lesswrong:"):
            id_to_idx.setdefault(f"lw:{item_id.split(':', 1)[1]}", idx)
        try:
            meta = json.loads(row["metadata_json"] or "{}")
        except ValueError:
            meta = {}
        if isinstance(meta, dict):
            ax = meta.get("arxiv_id")
            if ax:
                arxiv_to_idx.setdefault(str(ax), idx)
            oa = meta.get("openalex_id")
            if oa:
                id_to_idx.setdefault(f"openalex:{oa}", idx)
                id_to_idx.setdefault(f"oa:{oa}", idx)
    return id_to_idx, arxiv_to_idx


def _p95(vals: list[float]) -> float:
    if not vals:
        return 1.0
    s = sorted(vals)
    return s[min(len(s) - 1, int(len(s) * 0.95))] or 1.0


def build_similarity_graph(
    conn: sqlite3.Connection,
    instance: InstanceConfig,
    domain: DomainConfig,
    rows: list[sqlite3.Row],
    *,
    embedded_at: str,
    provider: EmbeddingProvider | None = None,
) -> tuple[list[str], list[tuple[int, int, float]]]:
    """Build hybrid graph: semantic kNN + direct citations/hyperlinks + bib coupling + co-citation."""
    ids = [str(row["item_id"]) for row in rows]
    n = len(ids)
    if n < 2:
        return ids, []

    by_id = cached_embeddings(
        conn,
        instance,
        rows,
        provider=provider,
        embedded_at=embedded_at,
    )
    cos = _centered_cosine_matrix([by_id[item_id] for item_id in ids])

    # --- 1. Semantic kNN (aligned with Neroli graph.py: k=12, no 0.30 hard cutoff) ---
    k = min(instance.tree_knn_k, n - 1)
    sem_cand: set[tuple[int, int]] = set()
    fallback_pairs: set[tuple[int, int]] = set()
    for i in range(n):
        row = cos[i].copy()
        row[i] = -np.inf
        top_idxs = np.argpartition(row, -k)[-k:]
        added_pos = False
        best_j = int(top_idxs[0])
        best_val = float(row[best_j])
        for j in top_idxs:
            j = int(j)
            val = float(row[j])
            if val > best_val:
                best_val = val
                best_j = j
            if val > 0.0:
                sem_cand.add((min(i, j), max(i, j)))
                added_pos = True
        if not added_pos:
            fallback_pairs.add((min(i, best_j), max(i, best_j)))

    # --- 2. Citation & hyperlink signals (direct, bibliographic coupling, co-citation) ---
    id_to_idx, arxiv_to_idx = _resolve_link_targets(rows)

    def resolve_target(dst: str) -> int | None:
        if dst in id_to_idx:
            return id_to_idx[dst]
        if dst.startswith("arxiv:"):
            return arxiv_to_idx.get(dst.split(":", 1)[1])
        return None

    direct_edges: dict[tuple[int, int], float] = {}
    refs_of: dict[int, set[str]] = defaultdict(set)
    out_in_corpus: dict[int, set[int]] = defaultdict(set)

    placeholders = ",".join("?" for _ in ids)
    try:
        link_rows = conn.execute(
            f"""
            SELECT src_item_id, dst_ref
            FROM item_links
            WHERE src_item_id IN ({placeholders})
            """,
            ids,
        ).fetchall()
    except sqlite3.OperationalError:
        link_rows = []

    for lk in link_rows:
        src_idx = id_to_idx.get(str(lk["src_item_id"]))
        if src_idx is None:
            continue
        dst = str(lk["dst_ref"])
        dst_idx = resolve_target(dst)
        if dst_idx is not None and dst_idx != src_idx:
            pair = (min(src_idx, dst_idx), max(src_idx, dst_idx))
            direct_edges[pair] = 1.0
            out_in_corpus[src_idx].add(dst_idx)
            refs_of[src_idx].add(f"card:{dst_idx}")
        else:
            refs_of[src_idx].add(dst)

    # Bibliographic coupling: standard IDF log(N / df), cos >= 0 guardrail
    df: Counter[str] = Counter()
    citers_of_ref: dict[str, list[int]] = defaultdict(list)
    for src_idx, rset in refs_of.items():
        for r in rset:
            df[r] += 1
            citers_of_ref[r].append(src_idx)

    max_df = max(20, int(0.15 * n))
    valid_refs = {r for r, c in df.items() if 2 <= c <= max_df}
    ref_weight = {r: math.log(n / df[r]) for r in valid_refs}
    node_norm_sq = {
        i: sum(ref_weight[r] ** 2 for r in rset if r in valid_refs)
        for i, rset in refs_of.items()
    }

    bib_dot: dict[tuple[int, int], float] = defaultdict(float)
    for r in valid_refs:
        w2 = ref_weight[r] ** 2
        nodes = sorted(citers_of_ref[r])
        for a_pos in range(len(nodes)):
            i = nodes[a_pos]
            for b_pos in range(a_pos + 1, len(nodes)):
                j = nodes[b_pos]
                bib_dot[(i, j)] += w2

    bib_cand: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for (i, j), dot in bib_dot.items():
        if float(cos[i, j]) < 0.0:
            continue
        denom = math.sqrt(node_norm_sq.get(i, 0.0) * node_norm_sq.get(j, 0.0))
        if denom <= 0.0:
            continue
        score = dot / denom
        if score >= instance.tree_bib_min_score:
            bib_cand[i].append((j, score))
            bib_cand[j].append((i, score))

    bib_edges: dict[tuple[int, int], float] = {}
    for i, nbrs in bib_cand.items():
        nbrs.sort(key=lambda kv: kv[1], reverse=True)
        for j, score in nbrs[: instance.tree_bib_top_k]:
            pair = (min(i, j), max(i, j))
            if score > bib_edges.get(pair, 0.0):
                bib_edges[pair] = score

    # Co-citation among in-corpus cards, with cos >= 0 guardrail
    cocite_dot: dict[tuple[int, int], float] = defaultdict(float)
    in_cite_norm_sq: dict[int, float] = defaultdict(float)
    for _citer, targets in out_in_corpus.items():
        if len(targets) < 2:
            continue
        w = 1.0 / math.log(1.0 + len(targets))
        w2 = w * w
        tlist = sorted(targets)
        for t in tlist:
            in_cite_norm_sq[t] += w2
        for a_pos in range(len(tlist)):
            i = tlist[a_pos]
            for b_pos in range(a_pos + 1, len(tlist)):
                j = tlist[b_pos]
                cocite_dot[(i, j)] += w2

    cocite_edges: dict[tuple[int, int], float] = {}
    for (i, j), dot in cocite_dot.items():
        if float(cos[i, j]) < 0.0:
            continue
        denom = math.sqrt(in_cite_norm_sq.get(i, 0.0) * in_cite_norm_sq.get(j, 0.0))
        if denom > 0.0:
            score = dot / denom
            if score >= instance.tree_cocite_min_score:
                cocite_edges[(i, j)] = score

    # --- 3. Combine signals with p95 normalization ---
    bib_cap = _p95(list(bib_edges.values()))
    cocite_cap = _p95(list(cocite_edges.values()))

    cand = sem_cand | set(bib_edges) | set(direct_edges) | set(cocite_edges)
    edges: list[tuple[int, int, float]] = []
    added_pairs: set[tuple[int, int]] = set()
    for pair in sorted(cand):
        i, j = pair
        e_n = max(0.0, float(cos[i, j]))
        b_n = min(1.0, bib_edges[pair] / bib_cap) if pair in bib_edges and bib_cap > 0 else 0.0
        co_n = (
            min(1.0, cocite_edges[pair] / cocite_cap)
            if pair in cocite_edges and cocite_cap > 0
            else 0.0
        )
        c_n = min(1.0, direct_edges.get(pair, 0.0) + co_n)
        weight = (
            instance.tree_sem_weight * e_n
            + instance.tree_bib_weight * b_n
            + instance.tree_cite_weight * c_n
        )
        if weight > 0.0:
            edges.append((i, j, weight))
            added_pairs.add(pair)

    for pair in sorted(fallback_pairs):
        if pair not in added_pairs:
            edges.append((pair[0], pair[1], 1e-9))

    return ids, edges


def build_hierarchy(
    ids: list[str],
    edges: list[tuple[int, int, float]],
    instance: InstanceConfig,
) -> list[dict]:
    """Neroli-style top-level Leiden followed by significant recursive splits."""
    if not ids:
        return []
    if len(ids) < instance.tree_split_min_size or not edges:
        return [{"members": list(range(len(ids))), "level": 1, "children": []}]
    try:
        import igraph
        import leidenalg
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "tree dependencies are missing; install requirements.txt in the Observatory .venv"
        ) from exc

    igraph.set_random_number_generator(random.Random(instance.tree_seed))
    full = igraph.Graph(n=len(ids))
    full.add_edges([(left, right) for left, right, _weight in edges])
    full.es["weight"] = [weight for _left, _right, weight in edges]

    def leiden(graph):
        return leidenalg.find_partition(
            graph,
            leidenalg.ModularityVertexPartition,
            weights="weight",
            seed=instance.tree_seed,
        )

    def significant(subgraph, observed: float) -> bool:
        if subgraph.ecount() < instance.tree_split_min_size:
            return False
        weights = list(subgraph.es["weight"])
        nulls: list[float] = []
        for _ in range(instance.tree_null_rewires):
            shuffled = subgraph.copy()
            shuffled.rewire(n=10 * shuffled.ecount())
            shuffled.es["weight"] = weights
            nulls.append(float(leiden(shuffled).modularity))
        return observed > mean(nulls) + instance.tree_split_z * pstdev(nulls)

    def recurse(node_indices: list[int], level: int) -> dict:
        leaf = {"members": node_indices, "level": level, "children": []}
        if len(node_indices) < instance.tree_split_min_size:
            return leaf
        subgraph = full.induced_subgraph(node_indices)
        partition = leiden(subgraph)
        if len(partition) < 2 or not significant(subgraph, float(partition.modularity)):
            return leaf
        children = [
            recurse([node_indices[local] for local in community], level + 1)
            for community in partition
        ]
        return {"members": node_indices, "level": level, "children": children}

    top = leiden(full)
    return [recurse(list(community), 1) for community in top]


def _flatten(forest: list[dict]) -> list[tuple[str, str | None, dict]]:
    flat: list[tuple[str, str | None, dict]] = []
    counter = 0

    def visit(node: dict, parent: str | None) -> None:
        nonlocal counter
        counter += 1
        cluster_id = f"c{counter:04d}"
        flat.append((cluster_id, parent, node))
        for child in node["children"]:
            visit(child, cluster_id)

    for root in forest:
        visit(root, None)
    return flat


def _cluster_label(
    conn: sqlite3.Connection,
    domain_id: str,
    item_ids: list[str],
    limit: int = 4,
) -> str:
    if not item_ids:
        return "(empty)"
    placeholders = ",".join("?" for _ in item_ids)
    item_rows = conn.execute(
        f"SELECT item_id, headline FROM items WHERE item_id IN ({placeholders})",
        item_ids,
    ).fetchall()
    topic_rows = conn.execute(
        f"""
        SELECT item_id, tag FROM domain_item_tags
        WHERE domain_id = ? AND item_id IN ({placeholders}) AND namespace = 'topic'
        """,
        (domain_id, *item_ids),
    ).fetchall()

    topics_by_item: dict[str, set[str]] = defaultdict(set)
    for r in topic_rows:
        topics_by_item[str(r["item_id"])].add(str(r["tag"]).strip().lower())

    counts: Counter[str] = Counter()
    for r in item_rows:
        iid = str(r["item_id"])
        seen: set[str] = set()
        for t in topics_by_item.get(iid, ()):
            if t and t not in _LABEL_STOPWORDS:
                seen.add(t)
        for word in re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", str(r["headline"]).lower()):
            if word not in _LABEL_STOPWORDS:
                seen.add(word)
        for tok in seen:
            counts[tok] += 1

    return " ".join(f"{tok}({n})" for tok, n in counts.most_common(limit)) or "(untagged)"


def _leaf_memberships(
    forest: list[dict],
    flat: list[tuple[str, str | None, dict]],
    edges: list[tuple[int, int, float]],
) -> tuple[dict[int, str], list[tuple[int, str]]]:
    primary: dict[int, str] = {}
    for cluster_id, _parent, node in flat:
        if not node["children"]:
            for item_index in node["members"]:
                primary[item_index] = cluster_id

    adjacency: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for left, right, weight in edges:
        adjacency[left].append((right, weight))
        adjacency[right].append((left, weight))
    secondary: list[tuple[int, str]] = []
    for item_index, neighbors in adjacency.items():
        total = sum(weight for _neighbor, weight in neighbors)
        if not total:
            continue
        own = primary.get(item_index)
        by_leaf: dict[str, float] = defaultdict(float)
        for neighbor, weight in neighbors:
            leaf = primary.get(neighbor)
            if leaf and leaf != own:
                by_leaf[leaf] += weight
        for leaf, weight in sorted(by_leaf.items(), key=lambda row: row[1], reverse=True)[:2]:
            if weight / total >= 0.15:
                secondary.append((item_index, leaf))
    return primary, secondary


def _persist_tree(
    conn: sqlite3.Connection,
    domain: DomainConfig,
    ids: list[str],
    forest: list[dict],
    edges: list[tuple[int, int, float]],
    *,
    snapshot_at: str,
    built_at: str,
    store_current: bool,
) -> tuple[int, int, int]:
    flat = _flatten(forest)
    primary, secondary = _leaf_memberships(forest, flat, edges)
    labels = {
        cluster_id: _cluster_label(
            conn, domain.domain_id, [ids[index] for index in node["members"]]
        )
        for cluster_id, _parent, node in flat
    }

    if store_current:
        conn.execute(
            "DELETE FROM domain_cluster_members WHERE domain_id = ?", (domain.domain_id,)
        )
        conn.execute("DELETE FROM domain_clusters WHERE domain_id = ?", (domain.domain_id,))
        for cluster_id, parent, node in flat:
            conn.execute(
                """
                INSERT INTO domain_clusters(
                    domain_id, cluster_id, parent_cluster_id, level, summary, built_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    domain.domain_id,
                    cluster_id,
                    parent,
                    node["level"],
                    labels[cluster_id],
                    built_at,
                ),
            )
        for item_index, cluster_id in primary.items():
            conn.execute(
                "INSERT INTO domain_cluster_members VALUES (?, ?, ?, 'primary')",
                (domain.domain_id, cluster_id, ids[item_index]),
            )
        for item_index, cluster_id in secondary:
            conn.execute(
                "INSERT OR IGNORE INTO domain_cluster_members VALUES (?, ?, ?, 'secondary')",
                (domain.domain_id, cluster_id, ids[item_index]),
            )

    conn.execute(
        "DELETE FROM tree_snapshot_members WHERE domain_id = ? AND snapshot_at = ?",
        (domain.domain_id, snapshot_at),
    )
    conn.execute(
        "DELETE FROM tree_snapshots WHERE domain_id = ? AND snapshot_at = ?",
        (domain.domain_id, snapshot_at),
    )
    for cluster_id, parent, node in flat:
        conn.execute(
            """
            INSERT INTO tree_snapshots(
                domain_id, snapshot_at, cluster_id, parent_cluster_id,
                level, summary, built_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                domain.domain_id,
                snapshot_at,
                cluster_id,
                parent,
                node["level"],
                labels[cluster_id],
                built_at,
            ),
        )
    for item_index, cluster_id in primary.items():
        conn.execute(
            "INSERT INTO tree_snapshot_members VALUES (?, ?, ?, ?, 'primary')",
            (domain.domain_id, snapshot_at, cluster_id, ids[item_index]),
        )
    for item_index, cluster_id in secondary:
        conn.execute(
            "INSERT OR IGNORE INTO tree_snapshot_members VALUES (?, ?, ?, ?, 'secondary')",
            (domain.domain_id, snapshot_at, cluster_id, ids[item_index]),
        )
    leaves = sum(1 for _cluster_id, _parent, node in flat if not node["children"])
    return len(flat), leaves, len(secondary)


def build_domain_tree(
    conn: sqlite3.Connection,
    instance: InstanceConfig,
    domain: DomainConfig,
    *,
    cutoff: str,
    built_at: str,
    provider: EmbeddingProvider | None = None,
    store_current: bool = True,
) -> TreeBuildResult:
    rows = load_domain_items(conn, instance, domain.domain_id, cutoff)
    ids, edges = build_similarity_graph(
        conn,
        instance,
        domain,
        rows,
        embedded_at=built_at,
        provider=provider,
    )
    forest = build_hierarchy(ids, edges, instance)
    clusters, leaves, secondary = _persist_tree(
        conn,
        domain,
        ids,
        forest,
        edges,
        snapshot_at=cutoff,
        built_at=built_at,
        store_current=store_current,
    )
    conn.commit()
    return TreeBuildResult(
        domain_id=domain.domain_id,
        snapshot_at=cutoff,
        items=len(ids),
        edges=len(edges),
        clusters=clusters,
        leaves=leaves,
        primary=len(ids),
        secondary=secondary,
    )


def backfill_weekly_snapshots(
    conn: sqlite3.Connection,
    instance: InstanceConfig,
    domain: DomainConfig,
    *,
    until: str,
    weeks: int,
    built_at: str,
    provider: EmbeddingProvider | None = None,
) -> list[TreeBuildResult]:
    if weeks < 1:
        raise ValueError("weeks must be at least 1")
    end = _parse_time(until)
    results: list[TreeBuildResult] = []
    for offset in reversed(range(weeks)):
        cutoff = _iso(end - timedelta(days=7 * offset))
        results.append(
            build_domain_tree(
                conn,
                instance,
                domain,
                cutoff=cutoff,
                built_at=built_at,
                provider=provider,
                store_current=offset == 0,
            )
        )
    return results
