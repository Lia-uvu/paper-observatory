from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine" / "src"))

from observatory import cli, db  # noqa: E402
from observatory.config import load_domain, load_instance  # noqa: E402
from observatory.models import ItemLink, NormalizedItem  # noqa: E402
from observatory.renderers.editorial import (  # noqa: E402
    existing_note_ids,
    note_path_for,
    render_inspect_pack,
    render_read_card_prompt,
    render_scan_pack,
    safe_item_filename,
)
from observatory.salience import apply_taste_scores, compute_domain_salience  # noqa: E402
from observatory.treesnap import render_tree_report  # noqa: E402


class EditorialAndStarMapTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        (self.root / "data").mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "data" / "papers.db"
        db.initialize(self.db_path, ROOT / "engine" / "migrations")
        self.conn = db.connect(self.db_path)
        base_instance = load_instance(ROOT / "instances" / "papers")
        self.domain = load_domain(base_instance, "interp")
        self.instance = base_instance.__class__(
            **{
                **base_instance.__dict__,
                "root": self.root,
                "database": "papers.db",
            }
        )
        db.sync_domain(
            self.conn,
            self.domain.domain_id,
            self.domain.name,
            self.domain.description,
            "domains/interp/domain.toml",
            "2026-12-01T00:00:00Z",
        )
        self.conn.commit()

    def tearDown(self) -> None:
        self.conn.close()
        self.tempdir.cleanup()

    def _add_item(
        self,
        *,
        source: str,
        external_id: str,
        kind: str = "paper",
        headline: str,
        content: str,
        published_at: str = "2026-12-05T00:00:00Z",
        tldr: str = "",
        endorsement: dict | None = None,
        links: tuple[ItemLink, ...] = (),
        cluster_id: str,
        secondary_clusters: tuple[str, ...] = (),
        vector: list[float] | None = None,
    ) -> str:
        item = NormalizedItem(
            source=source,
            external_id=external_id,
            version="v1",
            kind=kind,
            headline=headline,
            content=content,
            canonical_url=f"https://example.test/{external_id}",
            published_at=published_at,
            updated_at=published_at,
            tldr=tldr,
            endorsement=endorsement or {},
            links=links,
        )
        db.upsert_item(self.conn, item, "2026-12-14T00:00:00Z")
        db.touch_domain_item(self.conn, self.domain.domain_id, item.item_id, "2026-12-14T00:00:00Z")
        self.conn.execute(
            """
            INSERT INTO tree_snapshot_members(
                domain_id, snapshot_at, cluster_id, item_id, role
            ) VALUES (?, '2026-12-14T00:00:00Z', ?, ?, 'primary')
            """,
            (self.domain.domain_id, cluster_id, item.item_id),
        )
        for sec in secondary_clusters:
            self.conn.execute(
                """
                INSERT INTO tree_snapshot_members(
                    domain_id, snapshot_at, cluster_id, item_id, role
                ) VALUES (?, '2026-12-14T00:00:00Z', ?, ?, 'secondary')
                """,
                (self.domain.domain_id, sec, item.item_id),
            )
        if vector is not None:
            from observatory.embedding import content_hash, item_text

            ch = content_hash(item_text(headline, content))
            self.conn.execute(
                """
                INSERT INTO item_embeddings(item_id, model, content_hash, vector_json, embedded_at)
                VALUES (?, ?, ?, ?, '2026-12-14T00:00:00Z')
                """,
                (item.item_id, self.instance.embedding_model, ch, json.dumps(vector)),
            )
        return item.item_id

    def test_star_map_exposes_merged_subs_cold_titles_and_bridges(self) -> None:
        # Topic A (c0100) has merged parent c0101 -> sub-leaves c0102, c0103; plus cold leaf c0104
        # Topic B (c0200) has leaf c0201; cross-topic citation + secondary membership create <bridges>
        clusters = [
            ("c0100", None, 0, "circuits(4)"),
            ("c0101", "c0100", 1, "merged_circuits(3)"),
            ("c0102", "c0101", 2, "heads(2)"),
            ("c0103", "c0101", 2, "attribution(1)"),
            ("c0104", "c0100", 1, "old_probes(1)"),
            ("c0200", None, 0, "steering(2)"),
            ("c0201", "c0200", 1, "control(2)"),
        ]
        for cid, pid, lvl, summary in clusters:
            self.conn.execute(
                """
                INSERT INTO tree_snapshots(
                    domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at
                ) VALUES (?, '2026-12-14T00:00:00Z', ?, ?, ?, ?, '2026-12-14T00:00:00Z')
                """,
                (self.domain.domain_id, cid, pid, lvl, summary),
            )

        # Make enough recent leaves under c0200 so old c0104 gets pushed to <cold>
        for idx in range(1, 32):
            cid = f"c03{idx:02d}"
            self.conn.execute(
                """
                INSERT INTO tree_snapshots(
                    domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at
                ) VALUES (?, '2026-12-14T00:00:00Z', ?, 'c0200', 1, 'recent(1)', '2026-12-14T00:00:00Z')
                """,
                (self.domain.domain_id, cid),
            )
            self._add_item(
                source="openalex",
                external_id=f"W_REC_{idx}",
                headline=f"Recent Steering Study {idx}",
                content=f"Steering experiment {idx} across layers.",
                published_at="2026-12-10T00:00:00Z",
                endorsement={"cited_by_count": 10},
                cluster_id=cid,
            )

        # Merged c0101 (peak around 2026-09 so peak_age > 21, plus 1 fresh item so tier='mid' & not cold)
        id_a1 = self._add_item(
            source="openalex",
            external_id="W_A1",
            headline="Head Circuit Anchor",
            content="Causal ablation of attention heads.",
            published_at="2026-09-01T00:00:00Z",
            endorsement={"cited_by_count": 20},
            cluster_id="c0102",
        )
        self._add_item(
            source="openalex",
            external_id="W_A1b",
            headline="Head Circuit Followup",
            content="More causal ablation of attention heads.",
            published_at="2026-12-08T00:00:00Z",
            endorsement={"cited_by_count": 3},
            cluster_id="c0102",
        )
        self._add_item(
            source="openalex",
            external_id="W_A2",
            headline="Subleaf Attribution Bridge",
            content="Attribution paths connect to steering control.",
            published_at="2026-09-02T00:00:00Z",
            endorsement={"cited_by_count": 12},
            links=(ItemLink(dst_ref=id_a1, link_type="citation"),),
            cluster_id="c0103",
            secondary_clusters=("c0201",),
        )
        self._add_item(
            source="openalex",
            external_id="W_A2b",
            headline="Subleaf Attribution Second",
            content="More attribution paths.",
            published_at="2026-09-03T00:00:00Z",
            endorsement={"cited_by_count": 5},
            cluster_id="c0103",
        )
        # Very old cold leaf c0104
        self._add_item(
            source="lesswrong",
            external_id="LW_COLD",
            kind="blog",
            headline="Forgotten Cold Gem on Probes",
            content="Probe geometry observation.",
            published_at="2025-02-01T00:00:00Z",
            cluster_id="c0104",
        )
        # Steering paper in c0201 citing W_A1 across topics
        self._add_item(
            source="openalex",
            external_id="W_B1",
            headline="Optimal Control Bridges Circuits",
            content="LQR control over circuit heads.",
            published_at="2026-12-12T00:00:00Z",
            links=(ItemLink(dst_ref=id_a1, link_type="citation"),),
            cluster_id="c0201",
            secondary_clusters=("c0102",),
        )
        self.conn.commit()

        compute_domain_salience(
            self.conn,
            self.instance,
            self.domain,
            snapshot_at="2026-12-14T00:00:00Z",
            scored_at="2026-12-14T00:00:00Z",
        )
        self.conn.commit()

        xml = render_tree_report(
            self.conn,
            self.instance,
            self.domain,
            since=datetime(2026, 12, 7, tzinfo=timezone.utc),
            until=datetime(2026, 12, 14, tzinfo=timezone.utc),
            snapshot_at="2026-12-14T00:00:00Z",
        )
        self.assertIn("sub: c0103(", xml)
        self.assertIn("Subleaf Attribution Bridge", xml)
        self.assertIn("Forgotten Cold Gem on Probes", xml)
        self.assertIn("<bridges>", xml)
        self.assertIn('<channel topics="c0100+c0200"', xml)
        self.assertIn("<bridge topics=", xml)

    def test_editorial_renderers_and_notes_tracking(self) -> None:
        self.assertEqual(safe_item_filename("openalex:W123"), "openalex__W123.md")
        note_file = note_path_for(self.instance, "openalex:W123")
        note_file.parent.mkdir(parents=True, exist_ok=True)
        note_file.write_text("---\nitem_id: openalex:W123\n---\n", encoding="utf-8")
        noted = existing_note_ids(self.instance)
        self.assertIn("openalex:W123", noted)

        items = [
            {
                "item_id": "openalex:W123",
                "kind": "paper",
                "headline": "Mechanistic Test Paper",
                "content": "Full abstract sentence one. Full abstract sentence two with concrete metrics.",
                "tldr": "Short TLDR.",
                "canonical_url": "https://example.test/W123",
                "event_ts": "2026-12-10T00:00:00Z",
                "badge": "paper|in:3|ICML",
            }
        ]
        scan_md = render_scan_pack(
            domain_id="interp",
            snapshot_at="2026-12-14T00:00:00Z",
            cluster_ids=["c0146"],
            taste_text="Prefer crisp falsifications.",
            in_branch=items,
            citation_neighbors=[],
            semantic_salvage=[],
            noted_ids=noted,
        )
        self.assertIn("[已精读]", scan_md)
        self.assertIn("Full abstract sentence two with concrete metrics.", scan_md)
        self.assertIn("Prefer crisp falsifications.", scan_md)

        inspect_md = render_inspect_pack(
            domain_id="interp",
            snapshot_at="2026-12-14T00:00:00Z",
            taste_text="Prefer crisp falsifications.",
            items=items,
            citations={"openalex:W123": {"cites": ["openalex:W1 (Base)"], "cited_by": []}},
            external_critiques={
                "openalex:W123": {
                    "lw_comments": [],
                    "openreview": [{"rating": "6", "soundness": "3", "weaknesses": "Small N.", "limitations": ""}],
                }
            },
            noted_ids=noted,
        )
        self.assertIn("Small N.", inspect_md)
        self.assertIn("openalex:W1 (Base)", inspect_md)

        read_md = render_read_card_prompt(
            items[0],
            {"status": "ok", "source": "arxiv_html", "text": "Full paper text body.", "comments": [], "url": "https://arxiv.org/html/2612.00001"},
        )
        self.assertIn("evidence_level: full-text-checked", read_md)
        self.assertIn("## 3. 证据半径与硬事实", read_md)
        self.assertIn("Full paper text body.", read_md)

    def test_cli_scan_and_inspect_end_to_end(self) -> None:
        for cid, pid, lvl, summary in [
            ("c0100", None, 0, "root(3)"),
            ("c0101", "c0100", 1, "branch_a(2)"),
            ("c0102", "c0100", 1, "branch_b(1)"),
        ]:
            self.conn.execute(
                """
                INSERT INTO tree_snapshots(
                    domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at
                ) VALUES (?, '2026-12-14T00:00:00Z', ?, ?, ?, ?, '2026-12-14T00:00:00Z')
                """,
                (self.domain.domain_id, cid, pid, lvl, summary),
            )

        id_branch = self._add_item(
            source="openalex",
            external_id="W_BR",
            headline="Branch Paper",
            content="Main branch mechanism.",
            cluster_id="c0101",
            vector=[1.0, 0.0],
        )
        id_neighbor = self._add_item(
            source="openalex",
            external_id="W_NB",
            headline="Citation Neighbor Paper",
            content="Cited across branches.",
            links=(ItemLink(dst_ref=id_branch, link_type="citation"),),
            cluster_id="c0102",
            vector=[-0.5, 0.5],
        )
        id_salvage = self._add_item(
            source="openalex",
            external_id="W_SV",
            headline="Semantic Salvage Paper",
            content="Close in SPECTER2 space.",
            cluster_id="c0102",
            vector=[0.95, 0.05],
        )
        self.conn.commit()

        # Patch domain dir into temp instance root so cli.load_instance / load_domain works cleanly.
        (self.root / "domains" / "interp").mkdir(parents=True, exist_ok=True)
        (self.root / "domains" / "interp" / "domain.toml").write_text(
            (ROOT / "instances" / "papers" / "domains" / "interp" / "domain.toml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (self.root / "domains" / "interp" / "taste.md").write_text("Test taste.", encoding="utf-8")
        (self.root / "instance.toml").write_text(
            (ROOT / "instances" / "papers" / "instance.toml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )

        scan_out = self.root / "scan.md"
        rc_scan = cli.main(["scan", str(self.root), "interp", "c0101", "--out", str(scan_out)])
        self.assertEqual(rc_scan, 0)
        scan_text = scan_out.read_text(encoding="utf-8")
        self.assertIn(id_branch, scan_text)
        self.assertIn(id_neighbor, scan_text)
        self.assertIn(id_salvage, scan_text)

        inspect_out = self.root / "inspect.md"
        rc_inspect = cli.main(
            ["inspect", str(self.root), "interp", id_branch, id_neighbor, "--no-external", "--out", str(inspect_out)]
        )
        self.assertEqual(rc_inspect, 0)
        inspect_text = inspect_out.read_text(encoding="utf-8")
        self.assertIn(id_branch, inspect_text)
        self.assertIn(id_neighbor, inspect_text)

    def test_item_level_ignore_pin_override_and_cover_promotion(self) -> None:
        (self.root / "domains" / "interp").mkdir(parents=True, exist_ok=True)
        (self.root / "domains" / "interp" / "domain.toml").write_text(
            (ROOT / "instances" / "papers" / "domains" / "interp" / "domain.toml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (self.root / "instance.toml").write_text(
            (ROOT / "instances" / "papers" / "instance.toml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        for cid, pid, lvl, summary in [
            ("c0100", None, 0, "root(12)"),
            ("c0101", "c0100", 1, "circuits(12)"),
        ]:
            self.conn.execute(
                """
                INSERT INTO tree_snapshots(
                    domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at
                ) VALUES (?, '2026-12-14T00:00:00Z', ?, ?, ?, ?, '2026-12-14T00:00:00Z')
                """,
                (self.domain.domain_id, cid, pid, lvl, summary),
            )

        survey1 = self._add_item(
            source="openalex",
            external_id="W_SRV1",
            headline="A Survey of Mechanistic Interpretability",
            content="Broad overview of mechanistic interpretability.",
            published_at="2026-10-01T00:00:00Z",
            cluster_id="c0101",
            endorsement={"cited_by_count": 50},
        )
        survey2 = self._add_item(
            source="openalex",
            external_id="W_SRV2",
            headline="A Comprehensive Review of Circuits",
            content="Second broad survey.",
            published_at="2026-10-02T00:00:00Z",
            cluster_id="c0101",
            endorsement={"cited_by_count": 40},
        )
        ignored_noise = self._add_item(
            source="openalex",
            external_id="W_NOISE",
            headline="Fringe Projection Optical Metrology",
            content="Non-LLM optical metrology.",
            published_at="2026-10-03T00:00:00Z",
            cluster_id="c0101",
            endorsement={"cited_by_count": 60},
        )
        pinned_item = self._add_item(
            source="openalex",
            external_id="W_PIN",
            headline="Pinned Hard Finding on Patching",
            content="Shows key patching failure.",
            published_at="2026-10-04T00:00:00Z",
            cluster_id="c0101",
            endorsement={"cited_by_count": 10},
        )
        chal_item = self._add_item(
            source="openalex",
            external_id="W_CHAL",
            headline="Rebutting Activation Patching Assumptions",
            content="Sharp counterexample with zero citations yet.",
            published_at="2026-11-20T00:00:00Z",
            cluster_id="c0101",
            endorsement={"cited_by_count": 0},
        )
        for idx in range(7):
            self._add_item(
                source="openalex",
                external_id=f"W_FILL_{idx}",
                headline=f"Empirical Circuit Finding {idx}",
                content=f"Finding {idx}.",
                published_at=f"2026-10-{10 + idx:02d}T00:00:00Z",
                cluster_id="c0101",
                endorsement={"cited_by_count": 5 + idx},
            )
        self.conn.commit()

        # Explicit salience rows so we deterministically test landmark vs challenger promotion
        for iid, role, lscore, cscore in [
            (survey1, "landmark", 0.99, 0.0),
            (survey2, "landmark", 0.98, 0.0),
            (ignored_noise, "landmark", 1.00, 0.0),
            (pinned_item, "landmark", 0.90, 0.0),
            (chal_item, "challenger", 0.05, 0.95),
        ]:
            self.conn.execute(
                """
                INSERT INTO item_salience(
                    domain_id, snapshot_at, item_id, role, landmark_score, challenger_score, is_fresh, features_json, scored_at
                ) VALUES (?, '2026-12-14T00:00:00Z', ?, ?, ?, ?, 0, '{}', '2026-12-14T00:00:00Z')
                """,
                (self.domain.domain_id, iid, role, lscore, cscore),
            )
        self.conn.commit()

        # Test item-level ignore + pin overriding ignore via CLI
        self.assertEqual(cli.main(["ignore", str(self.root), "interp", ignored_noise, pinned_item]), 0)
        self.assertEqual(cli.main(["pin", str(self.root), "interp", pinned_item]), 0)

        xml = render_tree_report(
            self.conn,
            self.instance,
            self.domain,
            since=datetime(2026, 12, 7, tzinfo=timezone.utc),
            until=datetime(2026, 12, 14, tzinfo=timezone.utc),
            snapshot_at="2026-12-14T00:00:00Z",
        )
        self.assertNotIn(ignored_noise, xml)
        self.assertIn(pinned_item, xml)
        # Only at most one survey should occupy the anchor slots when non-surveys exist
        self.assertEqual(
            int(survey1 in xml) + int(survey2 in xml),
            1,
            msg=f"Expected survey capping to keep 1 survey, got:\n{xml}",
        )
        # Challenger item should be surfaced (promoted into an anchor or ◆ slot)
        self.assertIn(chal_item, xml)

        # Unignore removes the item-level tag
        self.assertEqual(cli.main(["unignore", str(self.root), "interp", ignored_noise]), 0)
        left = self.conn.execute(
            "SELECT COUNT(*) FROM domain_item_tags WHERE domain_id = ? AND tag = 'ignored' AND item_id = ?",
            (self.domain.domain_id, ignored_noise),
        ).fetchone()[0]
        self.assertEqual(left, 0)

    def test_non_fresh_challenger_scoring_and_crisp_survey_cap(self) -> None:
        (self.root / "domains" / "interp").mkdir(parents=True, exist_ok=True)
        (self.root / "domains" / "interp" / "domain.toml").write_text(
            (ROOT / "instances" / "papers" / "domains" / "interp" / "domain.toml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (self.root / "instance.toml").write_text(
            (ROOT / "instances" / "papers" / "instance.toml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        for cid, pid, lvl, summary in [
            ("c0100", None, 0, "root(6)"),
            ("c0101", "c0100", 1, "crisp(6)"),
        ]:
            self.conn.execute(
                """
                INSERT INTO tree_snapshots(
                    domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at
                ) VALUES (?, '2026-12-14T00:00:00Z', ?, ?, ?, ?, '2026-12-14T00:00:00Z')
                """,
                (self.domain.domain_id, cid, pid, lvl, summary),
            )

        s1 = self._add_item(
            source="openalex",
            external_id="W_CS1",
            headline="Survey One on Circuits",
            content="Broad survey.",
            published_at="2026-07-01T00:00:00Z",
            cluster_id="c0101",
            endorsement={"cited_by_count": 30},
        )
        s2 = self._add_item(
            source="openalex",
            external_id="W_CS2",
            headline="Systematic Review of Circuits",
            content="Second survey.",
            published_at="2026-07-02T00:00:00Z",
            cluster_id="c0101",
            endorsement={"cited_by_count": 25},
        )
        old_strong = self._add_item(
            source="openalex",
            external_id="W_OLD_STRONG",
            headline="Older Strong Rebuttal Citing Landmark",
            content="Cites landmark and has code.",
            published_at="2026-08-01T00:00:00Z",  # > 60 days old
            cluster_id="c0101",
            endorsement={"cited_by_count": 0, "code_urls": ["https://github.com/org/repo"]},
            links=(ItemLink(dst_ref=s1, link_type="citation"),),
        )
        old_weak = self._add_item(
            source="openalex",
            external_id="W_OLD_WEAK",
            headline="Older Unverified Experiment",
            content="No cites, no code.",
            published_at="2026-08-05T00:00:00Z",
            cluster_id="c0101",
            endorsement={"cited_by_count": 0},
        )
        old_second = self._add_item(
            source="openalex",
            external_id="W_OLD_SECOND",
            headline="Older Empirical Followup",
            content="Second empirical paper.",
            published_at="2026-08-10T00:00:00Z",
            cluster_id="c0101",
            endorsement={"cited_by_count": 0},
        )
        fresh_strong = self._add_item(
            source="openalex",
            external_id="W_FRESH_STRONG",
            headline="Fresh Rebuttal Citing Landmark",
            content="Fresh and cites landmark with code.",
            published_at="2026-12-10T00:00:00Z",
            cluster_id="c0101",
            endorsement={"cited_by_count": 0, "code_urls": ["https://github.com/org/fresh"]},
            links=(ItemLink(dst_ref=s1, link_type="citation"),),
        )
        # Ensure fresh >= 2 so dist_age <= 21 and fmt_leaf_crisp path is exercised
        self._add_item(
            source="openalex",
            external_id="W_FRESH_2",
            headline="Fresh Empirical Probe Analysis",
            content="Second fresh item to trigger crisp leaf rendering.",
            published_at="2026-12-11T00:00:00Z",
            cluster_id="c0101",
            endorsement={"cited_by_count": 0},
        )
        self.conn.commit()

        compute_domain_salience(
            self.conn,
            self.instance,
            self.domain,
            snapshot_at="2026-12-14T00:00:00Z",
            scored_at="2026-12-14T00:00:00Z",
        )
        self.conn.commit()

        sal = {
            r["item_id"]: r
            for r in self.conn.execute(
                "SELECT item_id, role, challenger_score FROM item_salience WHERE domain_id = ? AND snapshot_at = '2026-12-14T00:00:00Z'",
                (self.domain.domain_id,),
            ).fetchall()
        }
        self.assertGreater(sal[old_strong]["challenger_score"], 0.0)
        self.assertEqual(sal[old_strong]["role"], "endorsed")
        self.assertGreater(sal[fresh_strong]["challenger_score"], sal[old_strong]["challenger_score"])
        self.assertEqual(sal[old_weak]["role"], "unverified")

        xml = render_tree_report(
            self.conn,
            self.instance,
            self.domain,
            since=datetime(2026, 12, 7, tzinfo=timezone.utc),
            until=datetime(2026, 12, 14, tzinfo=timezone.utc),
            snapshot_at="2026-12-14T00:00:00Z",
        )
        # fmt_leaf_crisp must cap surveys at 1 when non-survey cards exist.
        self.assertEqual(int(s1 in xml) + int(s2 in xml), 1, msg=f"Got:\n{xml}")
        self.assertIn(old_strong, xml)
        self.assertIn(old_second, xml)

    def test_taste_score_persists_and_guides_cover_selection(self) -> None:
        (self.root / "domains" / "interp").mkdir(parents=True, exist_ok=True)
        (self.root / "domains" / "interp" / "domain.toml").write_text(
            (ROOT / "instances" / "papers" / "domains" / "interp" / "domain.toml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (self.root / "instance.toml").write_text(
            (ROOT / "instances" / "papers" / "instance.toml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        for cid, pid, lvl, summary in [
            ("c0100", None, 0, "root(6)"),
            ("c0101", "c0100", 1, "taste(6)"),
        ]:
            self.conn.execute(
                """
                INSERT INTO tree_snapshots(
                    domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at
                ) VALUES (?, '2026-12-14T00:00:00Z', ?, ?, ?, ?, '2026-12-14T00:00:00Z')
                """,
                (self.domain.domain_id, cid, pid, lvl, summary),
            )

        low_taste = self._add_item(
            source="openalex",
            external_id="W_LOW",
            headline="Noisy Vertical Wrapper",
            content="Non-LLM buzzword fluff.",
            published_at="2026-10-01T00:00:00Z",
            cluster_id="c0101",
            endorsement={"cited_by_count": 20},
        )
        high_taste = self._add_item(
            source="openalex",
            external_id="W_HIGH",
            headline="Sharp Mechanistic Counterexample",
            content="Clean causal debunking with zero mechanical signals.",
            published_at="2026-10-02T00:00:00Z",
            cluster_id="c0101",
            endorsement={"cited_by_count": 0},
        )
        for i in range(4):
            self._add_item(
                source="openalex",
                external_id=f"W_TFILL_{i}",
                headline=f"Filler Paper {i}",
                content=f"Filler {i}.",
                published_at=f"2026-10-{10 + i:02d}T00:00:00Z",
                cluster_id="c0101",
                endorsement={"cited_by_count": 5},
            )
        self.conn.commit()

        compute_domain_salience(
            self.conn,
            self.instance,
            self.domain,
            snapshot_at="2026-12-14T00:00:00Z",
            scored_at="2026-12-14T00:00:00Z",
        )
        updated = apply_taste_scores(
            self.conn,
            self.domain.domain_id,
            "2026-12-14T00:00:00Z",
            {low_taste: 0.10, high_taste: 0.95},
        )
        self.assertEqual(updated, 2)
        self.conn.commit()

        # Recomputing salience must preserve taste_score values.
        compute_domain_salience(
            self.conn,
            self.instance,
            self.domain,
            snapshot_at="2026-12-14T00:00:00Z",
            scored_at="2026-12-14T00:00:00Z",
        )
        self.conn.commit()
        kept = self.conn.execute(
            "SELECT item_id, taste_score FROM item_salience WHERE domain_id=? AND snapshot_at='2026-12-14T00:00:00Z' AND taste_score IS NOT NULL",
            (self.domain.domain_id,),
        ).fetchall()
        self.assertEqual({r["item_id"]: round(float(r["taste_score"]), 2) for r in kept}, {low_taste: 0.10, high_taste: 0.95})

        xml = render_tree_report(
            self.conn,
            self.instance,
            self.domain,
            since=datetime(2026, 12, 7, tzinfo=timezone.utc),
            until=datetime(2026, 12, 14, tzinfo=timezone.utc),
            snapshot_at="2026-12-14T00:00:00Z",
        )
        self.assertIn(high_taste, xml)
        self.assertIn("t:0.95", xml)

    def test_settled_cards_fingerprint_and_jaccard_matching(self) -> None:
        import hashlib

        (self.root / "domains" / "interp").mkdir(parents=True, exist_ok=True)
        (self.root / "domains" / "interp" / "domain.toml").write_text(
            (ROOT / "instances" / "papers" / "domains" / "interp" / "domain.toml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (self.root / "instance.toml").write_text(
            (ROOT / "instances" / "papers" / "instance.toml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        # Build topic c0100 with 1 hot leaf (c0101) and 2 quiet leaves (c0102 exact FP, c0103 Jaccard>=0.85)
        self.conn.execute(
            "INSERT INTO tree_snapshots(domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at) VALUES (?, '2026-12-14T00:00:00Z', 'c0100', NULL, 0, 'root(10)', '2026-12-14T00:00:00Z')",
            (self.domain.domain_id,),
        )
        self.conn.execute(
            "INSERT INTO tree_snapshots(domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at) VALUES (?, '2026-12-14T00:00:00Z', 'c0101', 'c0100', 1, 'hot(2)', '2026-12-14T00:00:00Z')",
            (self.domain.domain_id,),
        )
        for idx in range(2):
            self._add_item(
                source="openalex",
                external_id=f"W_HOT_{idx}",
                headline=f"Hot Recent Paper {idx}",
                content="Fresh paper.",
                published_at="2026-12-12T00:00:00Z",
                cluster_id="c0101",
            )
        # Enough recent filler leaves under c0200 to push c0102 & c0103 into settled tier
        self.conn.execute(
            "INSERT INTO tree_snapshots(domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at) VALUES (?, '2026-12-14T00:00:00Z', 'c0200', NULL, 0, 'filler(32)', '2026-12-14T00:00:00Z')",
            (self.domain.domain_id,),
        )
        for lf in range(32):
            cid = f"c02{lf + 1:02d}"
            self.conn.execute(
                "INSERT INTO tree_snapshots(domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at) VALUES (?, '2026-12-14T00:00:00Z', ?, 'c0200', 1, 'f(1)', '2026-12-14T00:00:00Z')",
                (self.domain.domain_id, cid),
            )
            for fj in range(3):
                self._add_item(
                    source="openalex",
                    external_id=f"W_F_{lf}_{fj}",
                    headline=f"Fresh Filler {lf}-{fj}",
                    content="Filler.",
                    published_at="2026-12-12T00:00:00Z",
                    cluster_id=cid,
                    endorsement={"cited_by_count": 30},
                )

        self.conn.execute(
            "INSERT INTO tree_snapshots(domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at) VALUES (?, '2026-12-14T00:00:00Z', 'c0102', 'c0100', 1, 'exact(1)', '2026-12-14T00:00:00Z')",
            (self.domain.domain_id,),
        )
        exact_id = self._add_item(
            source="openalex",
            external_id="W_EXACT",
            headline="Exact Fingerprint Paper",
            content="Quiet paper.",
            published_at="2026-06-01T00:00:00Z",
            cluster_id="c0102",
        )
        self.conn.execute(
            "INSERT INTO tree_snapshots(domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at) VALUES (?, '2026-12-14T00:00:00Z', 'c0103', 'c0100', 1, 'jacc(7)', '2026-12-14T00:00:00Z')",
            (self.domain.domain_id,),
        )
        jacc_ids = [
            self._add_item(
                source="openalex",
                external_id=f"W_JC_{k}",
                headline=f"Jaccard Paper {k}",
                content="Quiet group.",
                published_at="2026-06-02T00:00:00Z",
                cluster_id="c0103",
            )
            for k in range(7)
        ]
        self.conn.commit()

        compute_domain_salience(
            self.conn,
            self.instance,
            self.domain,
            snapshot_at="2026-12-14T00:00:00Z",
            scored_at="2026-12-14T00:00:00Z",
        )
        # Keep the extra 7th item low-taste so Jaccard matching (6/7=0.857) stays settled without new-voice wakeup.
        apply_taste_scores(
            self.conn,
            self.domain.domain_id,
            "2026-12-14T00:00:00Z",
            {jacc_ids[6]: 0.30},
        )
        self.conn.commit()

        exact_fp = hashlib.sha256(exact_id.encode("utf-8")).hexdigest()[:16]
        # 6 of 7 overlap => Jaccard = 6/7 = 0.857 >= 0.85
        settled_file = self.root / "workbench" / "interp" / "settled-cards.json"
        settled_file.parent.mkdir(parents=True, exist_ok=True)
        settled_file.write_text(
            json.dumps(
                [
                    {
                        "fingerprint": exact_fp,
                        "item_ids": [exact_id],
                        "summary": f"研究静态激活几何（{exact_id}）。",
                    },
                    {
                        "fingerprint": "different_fp_0000",
                        "item_ids": jacc_ids[:6],
                        "summary": f"压缩索引六篇方法对照（{jacc_ids[0]}）。",
                    },
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        xml = render_tree_report(
            self.conn,
            self.instance,
            self.domain,
            since=datetime(2026, 12, 7, tzinfo=timezone.utc),
            until=datetime(2026, 12, 14, tzinfo=timezone.utc),
            snapshot_at="2026-12-14T00:00:00Z",
        )
        self.assertNotIn("<cold ", xml)
        self.assertIn("<settled ", xml)
        self.assertIn("summary: 研究静态激活几何", xml)
        self.assertIn("summary: 压缩索引六篇方法对照", xml)

    def test_anchor_matching_and_uncovered_high_taste_wakeup(self) -> None:
        (self.root / "domains" / "interp").mkdir(parents=True, exist_ok=True)
        (self.root / "domains" / "interp" / "domain.toml").write_text(
            (ROOT / "instances" / "papers" / "domains" / "interp" / "domain.toml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (self.root / "instance.toml").write_text(
            (ROOT / "instances" / "papers" / "instance.toml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        # Topic c0200 with 32 strong recent filler leaves to keep quiet leaves in settled tier unless woken
        self.conn.execute(
            "INSERT INTO tree_snapshots(domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at) VALUES (?, '2026-12-14T00:00:00Z', 'c0200', NULL, 0, 'filler(64)', '2026-12-14T00:00:00Z')",
            (self.domain.domain_id,),
        )
        for lf in range(32):
            cid = f"c02{lf + 1:02d}"
            self.conn.execute(
                "INSERT INTO tree_snapshots(domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at) VALUES (?, '2026-12-14T00:00:00Z', ?, 'c0200', 1, 'f(2)', '2026-12-14T00:00:00Z')",
                (self.domain.domain_id, cid),
            )
            for j in range(2):
                self._add_item(
                    source="openalex",
                    external_id=f"W_AF_{lf}_{j}",
                    headline=f"Strong Filler {lf}-{j}",
                    content="Filler.",
                    published_at="2026-12-12T00:00:00Z",
                    cluster_id=cid,
                    endorsement={"cited_by_count": 20},
                )

        self.conn.execute(
            "INSERT INTO tree_snapshots(domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at) VALUES (?, '2026-12-14T00:00:00Z', 'c0100', NULL, 0, 'root(10)', '2026-12-14T00:00:00Z')",
            (self.domain.domain_id,),
        )
        # Cluster 1 (jittered): old card had 8 items, current cluster has 6 of them (Jaccard=0.75 < 0.85),
        # but both anchors remain and uncovered_high_taste == 0 => must STAY <settled> reusing old card.
        self.conn.execute(
            "INSERT INTO tree_snapshots(domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at) VALUES (?, '2026-12-14T00:00:00Z', 'c0101', 'c0100', 1, 'jitter(6)', '2026-12-14T00:00:00Z')",
            (self.domain.domain_id,),
        )
        jitter_ids = [
            self._add_item(
                source="openalex",
                external_id=f"W_JIT_{k}",
                headline=f"Jitter Member {k}",
                content="Already indexed.",
                published_at="2026-06-01T00:00:00Z",
                cluster_id="c0101",
            )
            for k in range(6)
        ]
        # Cluster 2 (new voice): high Jaccard (9/10=0.90) with old card, PLUS 1 uncovered older paper with taste=0.85
        self.conn.execute(
            "INSERT INTO tree_snapshots(domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at) VALUES (?, '2026-12-14T00:00:00Z', 'c0102', 'c0100', 1, 'wake(10)', '2026-12-14T00:00:00Z')",
            (self.domain.domain_id,),
        )
        wake_old = [
            self._add_item(
                source="openalex",
                external_id=f"W_WK_OLD_{k}",
                headline=f"Old Indexed Member {k}",
                content="Already indexed.",
                published_at="2026-06-02T00:00:00Z",
                cluster_id="c0102",
            )
            for k in range(9)
        ]
        wake_new = self._add_item(
            source="openalex",
            external_id="W_WK_NEW",
            headline="New High-Taste Uncovered Paper",
            content="Brings a genuinely new voice even though Jaccard is 0.90.",
            published_at="2026-08-01T00:00:00Z",  # not fresh by date!
            cluster_id="c0102",
        )
        self.conn.commit()

        compute_domain_salience(
            self.conn,
            self.instance,
            self.domain,
            snapshot_at="2026-12-14T00:00:00Z",
            scored_at="2026-12-14T00:00:00Z",
        )
        apply_taste_scores(
            self.conn,
            self.domain.domain_id,
            "2026-12-14T00:00:00Z",
            {wake_new: 0.85, **{x: 0.40 for x in jitter_ids + wake_old}},
        )
        self.conn.commit()

        settled_file = self.root / "workbench" / "interp" / "settled-cards.json"
        settled_file.parent.mkdir(parents=True, exist_ok=True)
        settled_file.write_text(
            json.dumps(
                [
                    {
                        "fingerprint": "stale_fp_1",
                        "item_ids": jitter_ids + ["openalex:W_JIT_DROPPED_1", "openalex:W_JIT_DROPPED_2"],
                        "anchor_ids": jitter_ids[:2],
                        "summary": f"边界抖动后仍保留核心锚点（{jitter_ids[0]}）。",
                    },
                    {
                        "fingerprint": "stale_fp_2",
                        "item_ids": wake_old,
                        "anchor_ids": wake_old[:2],
                        "summary": f"旧版九篇索引（{wake_old[0]}）。",
                    },
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        xml = render_tree_report(
            self.conn,
            self.instance,
            self.domain,
            since=datetime(2026, 12, 7, tzinfo=timezone.utc),
            until=datetime(2026, 12, 14, tzinfo=timezone.utc),
            snapshot_at="2026-12-14T00:00:00Z",
        )
        # Jittered cluster reuses card and stays inside <settled>
        self.assertIn("summary: 边界抖动后仍保留核心锚点", xml)
        self.assertNotIn('<leaf id="c0101"', xml)
        # New high-taste voice wakes c0102 out of <settled> into an expanded <leaf>
        self.assertIn('<leaf id="c0102"', xml)
        self.assertIn(wake_new, xml)


if __name__ == "__main__":
    unittest.main()
