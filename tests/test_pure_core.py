"""Pure black-box unit tests for salience_core and treesnap_core (no SQLite/FS)."""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine" / "src"))

from observatory import salience_core, treesnap_core  # noqa: E402


class SalienceCoreTest(unittest.TestCase):
    def test_venue_classification(self) -> None:
        self.assertTrue(salience_core.is_preprint_repo("arXiv"))
        self.assertTrue(salience_core.is_preprint_repo("LessWrong"))
        self.assertFalse(salience_core.is_preprint_repo("ICLR 2026"))
        self.assertFalse(salience_core.is_peer_reviewed_venue("arXiv", peer_review=True))
        self.assertTrue(salience_core.is_peer_reviewed_venue("ICML 2026"))
        self.assertTrue(salience_core.is_peer_reviewed_venue("Custom Venue", peer_review="blind"))
        self.assertFalse(salience_core.is_peer_reviewed_venue("Custom Venue", peer_review=""))

    def test_citerank_and_rrf_and_lw_percentiles(self) -> None:
        self.assertEqual(salience_core.compute_citerank(0, [], [], tau_days=90.0), [])
        # Node 1 is cited by nodes 0 and 2, so it should outrank uncited node 0.
        ranks = salience_core.compute_citerank(
            3, [[1], [], [1]], [10.0, 10.0, 10.0], tau_days=90.0
        )
        self.assertAlmostEqual(sum(ranks), 1.0, places=6)
        self.assertGreater(ranks[1], ranks[0])

        rrf = salience_core.rrf_contributions(
            [0, 1, 2], [0.0, 10.0, 10.0], ["a", "z_item", "a_item"], rrf_k=60
        )
        self.assertNotIn(0, rrf)
        # Tie-break by item_id ascending: a_item (idx 2) ranks 1st.
        self.assertAlmostEqual(rrf[2], 1.0 / 61)
        self.assertAlmostEqual(rrf[1], 1.0 / 62)

        lw_pct = salience_core.lw_subset_percentiles(
            3,
            ["arxiv", "lesswrong", "lesswrong"],
            [0, 20, 100],
            [0, 10, 50],
        )
        self.assertEqual(lw_pct[0], 0.0)
        self.assertGreater(lw_pct[2], lw_pct[1])
        self.assertAlmostEqual(lw_pct[2], 1.0)

    def test_dual_lane_non_fresh_pool_and_taste_preservation(self) -> None:
        items = [
            {
                "cluster_id": "c01",
                "item_id": "arxiv:2501.0001",
                "kind": "arxiv",
                "event_ts": "2025-01-10T00:00:00Z",
                "endorsement_json": json.dumps({"cited_by_count": 40, "venue": "ICLR 2025"}),
                "metadata_json": json.dumps({"arxiv_id": "2501.0001"}),
            },
            {
                "cluster_id": "c01",
                "item_id": "arxiv:2506.0002",
                "kind": "arxiv",
                "event_ts": "2025-06-10T00:00:00Z",
                "endorsement_json": json.dumps({"cited_by_count": 0, "code_urls": ["https://example.com/repo"]}),
                "metadata_json": json.dumps({"arxiv_id": "2506.0002"}),
            },
            {
                "cluster_id": "c01",
                "item_id": "arxiv:2612.0003",
                "kind": "arxiv",
                "event_ts": "2026-12-20T00:00:00Z",
                "endorsement_json": json.dumps({"cited_by_count": 0, "code_urls": ["https://example.com/new"]}),
                "metadata_json": json.dumps({"arxiv_id": "2612.0003"}),
            },
        ]
        # Give all three extra uncited filler peers so k_top stays 1 and 2506.0002 is non-landmark.
        for idx in range(4, 7):
            items.append({
                "cluster_id": "c01",
                "item_id": f"arxiv:2503.000{idx}",
                "kind": "arxiv",
                "event_ts": "2025-03-01T00:00:00Z",
                "endorsement_json": "{}",
                "metadata_json": "{}",
            })
        links = [
            ("arxiv:2506.0002", "arxiv:2501.0001"),
            ("arxiv:2612.0003", "arxiv:2501.0001"),
            ("arxiv:2506.0002", "arxiv:shared-ref"),
            ("arxiv:2612.0003", "arxiv:shared-ref"),
        ]
        res = salience_core.compute_salience_records(
            items,
            links,
            snapshot_at="2026-12-25T00:00:00Z",
            prev_ids={
                "arxiv:2501.0001",
                "arxiv:2506.0002",
                "arxiv:2503.0004",
                "arxiv:2503.0005",
                "arxiv:2503.0006",
            },
            taste_by_item={"arxiv:2506.0002": 0.91},
            cold_start_days=60,
        )
        by_id = {r.item_id: r for r in res.records}
        self.assertEqual(by_id["arxiv:2501.0001"].role, "landmark")
        self.assertEqual(by_id["arxiv:2612.0003"].role, "challenger")
        self.assertTrue(by_id["arxiv:2612.0003"].is_fresh)
        # Non-fresh non-landmark item stays endorsed, preserves taste_score, and gets 0.85x pool score.
        older = by_id["arxiv:2506.0002"]
        self.assertEqual(older.role, "endorsed")
        self.assertFalse(older.is_fresh)
        self.assertEqual(older.taste_score, 0.91)
        self.assertGreater(older.challenger_score, 0.0)
        self.assertAlmostEqual(
            older.challenger_score,
            0.85 * by_id["arxiv:2612.0003"].challenger_score,
            places=8,
        )
        self.assertEqual(res.counts["landmark"], 1)
        self.assertEqual(res.counts["challenger"], 1)
        self.assertEqual(res.counts["endorsed"], 1)
        self.assertEqual(res.counts["unverified"], 3)


class TreesnapCoreTest(unittest.TestCase):
    def test_badge_and_taste_helpers(self) -> None:
        self.assertEqual(
            treesnap_core._short_venue("International Conference on Learning Representations"),
            "ICLR",
        )
        self.assertEqual(treesnap_core._taste_mult({"taste_score": None}), 1.0)
        self.assertAlmostEqual(treesnap_core._taste_mult({"taste_score": 0.0}), 0.4)
        self.assertAlmostEqual(treesnap_core._taste_mult({"taste_score": 1.0}), 1.6)
        self.assertAlmostEqual(
            treesnap_core._effective_challenger({"challenger_score": 0.0, "taste_score": 0.85}),
            0.015 * (0.4 + 1.2 * 0.85),
        )
        badge = treesnap_core._format_badge({
            "kind": "arxiv",
            "role": "challenger",
            "taste_score": 0.80,
            "features": {
                "in_cites": 2,
                "cited_by_count": 10,
                "has_code": True,
                "cites_landmark": 1,
                "has_peer_review": True,
                "venue": "NeurIPS 2026",
            },
        })
        self.assertEqual(badge, "arxiv|in:2|cite:10|code|lm:1|t:0.8|NeurIPS")

    def test_empty_stats_fallback(self) -> None:
        out = treesnap_core.render_tree_report_pure(
            domain_id="interp",
            timezone_name="UTC",
            since=datetime(2026, 12, 18, tzinfo=timezone.utc),
            until=datetime(2026, 12, 25, tzinfo=timezone.utc),
            snapshot_at="2026-12-25T00:00:00Z",
            previous_snapshot_at=None,
            cluster_rows=[{"cluster_id": "c0", "parent_cluster_id": None, "level": 0, "summary": "empty"}],
            member_rows=[],
            sal_by_id={},
            baseline_ids=None,
            ignored_ids=set(),
            pinned_ids=set(),
            settled_cache=[],
            secondary_members=[],
            item_links=[],
        )
        self.assertEqual(out, "（2026-12-25 尚无可见聚类节点）\n")

    def test_settled_matching_pinned_override_and_bridges(self) -> None:
        # Build enough leaf units (>14 strong + >16 mid) so quiet leaves fall into <settled>.
        cluster_rows = [
            {"cluster_id": "t0", "parent_cluster_id": None, "level": 0, "summary": "circuits"},
            {"cluster_id": "t1", "parent_cluster_id": None, "level": 0, "summary": "sae"},
        ]
        member_rows = []
        sal_by_id = {}
        # 2 leaves in t0 with fingerprint-matched and anchor-matched settled cards + 1 ignored + 1 pinned.
        settled_ids = [f"arxiv:s1.{i}" for i in range(4)]
        fp = hashlib.sha256("\n".join(sorted(settled_ids)).encode("utf-8")).hexdigest()[:16]
        cluster_rows.append({"cluster_id": "c_fp", "parent_cluster_id": "t0", "level": 1, "summary": "settled_fp"})
        for iid in settled_ids:
            member_rows.append({
                "cluster_id": "c_fp",
                "item_id": iid,
                "kind": "arxiv",
                "headline": f"FP Paper {iid}",
                "tldr": "",
                "event_ts": "2025-01-01T00:00:00Z",
                "endorsement_json": "{}",
                "metadata_json": "{}",
            })
            sal_by_id[iid] = {
                "role": "unverified",
                "landmark_score": 0.0,
                "challenger_score": 0.0,
                "taste_score": 0.1,
                "is_fresh": 0,
                "features_json": "{}",
            }

        # Pinned item inside a cluster where everything is also in ignored_ids -> pinned wins.
        cluster_rows.append({"cluster_id": "c_pin", "parent_cluster_id": "t0", "level": 1, "summary": "pinned_topic"})
        member_rows.append({
            "cluster_id": "c_pin",
            "item_id": "arxiv:pin1",
            "kind": "arxiv",
            "headline": "Pinned Beats Ignore",
            "tldr": "",
            "event_ts": "2026-12-20T00:00:00Z",
            "endorsement_json": "{}",
            "metadata_json": "{}",
        })
        sal_by_id["arxiv:pin1"] = {
            "role": "landmark",
            "landmark_score": 0.9,
            "challenger_score": 0.0,
            "taste_score": 0.9,
            "is_fresh": 1,
            "features_json": json.dumps({"in_cites": 1}),
        }

        # Ignored-only leaf.
        cluster_rows.append({"cluster_id": "c_ign", "parent_cluster_id": "t0", "level": 1, "summary": "noise_topic"})
        member_rows.append({
            "cluster_id": "c_ign",
            "item_id": "arxiv:ign1",
            "kind": "arxiv",
            "headline": "Noise Paper",
            "tldr": "",
            "event_ts": "2025-01-02T00:00:00Z",
            "endorsement_json": "{}",
            "metadata_json": "{}",
        })

        # Bridge item in t1 citing arxiv:pin1 in t0 and having secondary membership in c_pin.
        cluster_rows.append({"cluster_id": "c_t1", "parent_cluster_id": "t1", "level": 1, "summary": "bridge_topic"})
        member_rows.append({
            "cluster_id": "c_t1",
            "item_id": "arxiv:br1",
            "kind": "arxiv",
            "headline": "Bridge Paper",
            "tldr": "",
            "event_ts": "2026-12-22T00:00:00Z",
            "endorsement_json": "{}",
            "metadata_json": "{}",
        })
        sal_by_id["arxiv:br1"] = {
            "role": "challenger",
            "landmark_score": 0.2,
            "challenger_score": 0.5,
            "taste_score": 0.8,
            "is_fresh": 1,
            "features_json": "{}",
        }

        # Add 32 higher-scored filler leaves so c_fp lands in the <settled> tier.
        for k in range(32):
            cid = f"c_hot_{k:02d}"
            iid = f"arxiv:hot.{k:02d}"
            cluster_rows.append({"cluster_id": cid, "parent_cluster_id": "t0", "level": 1, "summary": f"hot{k}"})
            member_rows.append({
                "cluster_id": cid,
                "item_id": iid,
                "kind": "arxiv",
                "headline": f"Hot Paper {k}",
                "tldr": "",
                "event_ts": "2026-12-10T00:00:00Z",
                "endorsement_json": "{}",
                "metadata_json": "{}",
            })
            sal_by_id[iid] = {
                "role": "landmark",
                "landmark_score": 0.5,
                "challenger_score": 0.1,
                "taste_score": 0.8,
                "is_fresh": 0,
                "features_json": json.dumps({"in_cites": 1}),
            }

        settled_cache = [
            {
                "fingerprint": fp,
                "item_ids": settled_ids,
                "anchor_ids": settled_ids[:2],
                "summary": "Fingerprint settled summary line.",
            }
        ]
        out = treesnap_core.render_tree_report_pure(
            domain_id="interp",
            timezone_name="UTC",
            since=datetime(2026, 12, 18, tzinfo=timezone.utc),
            until=datetime(2026, 12, 25, tzinfo=timezone.utc),
            snapshot_at="2026-12-25T00:00:00Z",
            previous_snapshot_at="2026-12-18T00:00:00Z",
            cluster_rows=cluster_rows,
            member_rows=member_rows,
            sal_by_id=sal_by_id,
            baseline_ids={f"arxiv:hot.{k:02d}" for k in range(32)} | set(settled_ids) | {"arxiv:ign1"},
            ignored_ids={"arxiv:pin1", "arxiv:ign1"},
            pinned_ids={"arxiv:pin1"},
            settled_cache=settled_cache,
            secondary_members=[("arxiv:br1", "c_pin")],
            item_links=[("arxiv:br1", "arxiv:pin1")],
        )
        self.assertIn('pinned="1"', out)
        self.assertIn("Pinned Beats Ignore (arxiv:pin1)", out)
        self.assertIn("<ignored ", out)
        self.assertIn("c_ign", out)
        self.assertIn("<settled ", out)
        self.assertIn("Fingerprint settled summary line.", out)
        self.assertIn("<bridges>", out)
        self.assertIn('topics="t0+t1"', out)
        self.assertIn("Bridge Paper (arxiv:br1)", out)


if __name__ == "__main__":
    unittest.main()
