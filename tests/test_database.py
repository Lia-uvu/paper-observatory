from __future__ import annotations

import sqlite3
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine" / "src"))

from observatory import db  # noqa: E402
from observatory.config import load_domain, load_instance, load_queries, load_taxonomy  # noqa: E402
from observatory.models import Author, ItemLink, NormalizedItem  # noqa: E402
from observatory.renderers import build_workbench  # noqa: E402
from observatory.curation import export_workbench  # noqa: E402
from observatory.salience import compute_domain_salience, is_peer_reviewed_venue, is_preprint_repo  # noqa: E402
from observatory.sources.openalex import is_pure_zenodo, normalize_work  # noqa: E402
from observatory.tagging import compile_rules, topic_tags  # noqa: E402
from observatory.tree import build_domain_tree, build_similarity_graph, load_domain_items  # noqa: E402
from observatory.treesnap import render_tree_report  # noqa: E402


def sample_item(*, version: str = "v1", updated_at: str = "2026-07-18T12:00:00Z") -> NormalizedItem:
    return NormalizedItem(
        source="arxiv",
        external_id="2607.00001",
        version=version,
        kind="paper",
        headline="Testing revealed preferences in language models",
        content="We study opt-out behavior and possible distress in an LLM.",
        canonical_url="https://arxiv.org/abs/2607.00001",
        published_at="2026-07-18T12:00:00Z",
        updated_at=updated_at,
        authors=(Author("A. Author", "Example Lab"),),
        source_tags=("cs.AI",),
        metadata={"primary_category": "cs.AI"},
    )


class DatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tempdir.name) / "papers.db"
        db.initialize(self.db_path, ROOT / "engine" / "migrations")
        self.conn = db.connect(self.db_path)
        db.sync_domain(
            self.conn,
            "interp",
            "Interpretability",
            "",
            "domains/interp/domain.toml",
            "2026-07-19T00:00:00Z",
        )

    def tearDown(self) -> None:
        self.conn.close()
        self.tempdir.cleanup()

    def test_item_upsert_versions_and_fts(self) -> None:
        first = db.upsert_item(self.conn, sample_item(), "2026-07-19T00:00:00Z")
        second = db.upsert_item(
            self.conn,
            sample_item(version="v2", updated_at="2026-07-19T12:00:00Z"),
            "2026-07-20T00:00:00Z",
        )
        self.conn.commit()

        self.assertTrue(first.inserted)
        self.assertTrue(second.updated)
        row = self.conn.execute("SELECT current_version, first_seen_at FROM items").fetchone()
        self.assertEqual(row["current_version"], "v2")
        self.assertEqual(row["first_seen_at"], "2026-07-19T00:00:00Z")
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM item_versions").fetchone()[0], 2)
        hit = self.conn.execute(
            "SELECT item_id FROM items_fts WHERE items_fts MATCH 'revealed AND preferences'"
        ).fetchone()
        self.assertEqual(hit["item_id"], "arxiv:2607.00001")

    def test_older_version_does_not_replace_current_card(self) -> None:
        db.upsert_item(
            self.conn,
            sample_item(version="v2", updated_at="2026-07-19T12:00:00Z"),
            "2026-07-20T00:00:00Z",
        )
        outcome = db.upsert_item(
            self.conn,
            sample_item(version="v1", updated_at="2026-07-18T12:00:00Z"),
            "2026-07-21T00:00:00Z",
        )
        row = self.conn.execute("SELECT current_version, updated_at FROM items").fetchone()
        self.assertFalse(outcome.updated)
        self.assertEqual(row["current_version"], "v2")
        self.assertEqual(row["updated_at"], "2026-07-19T12:00:00Z")

    def test_domain_membership_and_tags_are_isolated(self) -> None:
        item = sample_item()
        db.upsert_item(self.conn, item, "2026-07-20T00:00:00Z")
        db.sync_domain(
            self.conn,
            "other-domain",
            "Other Domain",
            "",
            "domains/other-domain/domain.toml",
            "2026-07-20T00:00:00Z",
        )
        for domain_id in ("interp", "other-domain"):
            db.touch_domain_item(self.conn, domain_id, item.item_id, "2026-07-20T00:00:00Z")
        db.add_domain_tag(
            self.conn,
            "interp",
            item.item_id,
            "topic",
            "mechanistic-circuits",
            "taxonomy.json",
            "2026-07-20T00:00:00Z",
        )
        self.conn.commit()

        interp_count = self.conn.execute(
            "SELECT COUNT(*) FROM domain_item_tags WHERE domain_id = 'interp'"
        ).fetchone()[0]
        other_count = self.conn.execute(
            "SELECT COUNT(*) FROM domain_item_tags WHERE domain_id = 'other-domain'"
        ).fetchone()[0]
        self.assertEqual(interp_count, 1)
        self.assertEqual(other_count, 0)

    def test_report_is_scoped_to_domain(self) -> None:
        item = sample_item()
        db.upsert_item(self.conn, item, "2026-07-20T00:00:00Z")
        db.touch_domain_item(self.conn, "interp", item.item_id, "2026-07-20T00:00:00Z")
        db.add_domain_tag(
            self.conn,
            "interp",
            item.item_id,
            "topic",
            "mechanistic-circuits",
            "taxonomy.json",
            "2026-07-20T00:00:00Z",
        )
        self.conn.commit()
        instance = load_instance(ROOT / "instances" / "papers")
        domain = load_domain(instance, "interp")
        report = build_workbench(
            self.conn,
            instance,
            domain,
            since=datetime(2026, 7, 17, tzinfo=timezone.utc),
            until=datetime(2026, 7, 21, tzinfo=timezone.utc),
            created_at="2026-07-21T00:00:00Z",
        )
        self.assertIn("本窗口首次发表：taxonomy 命中 1 / domain 候选 1", report)
        self.assertIn("本窗口首次发现：taxonomy 命中 1 / domain 候选 1", report)
        self.assertIn("mechanistic-circuits: 1", report)


class MigrationTests(unittest.TestCase):
    def test_v1_project_data_migrates_to_model_welfare_domain(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            db_path = Path(tempdir) / "papers.db"
            conn = sqlite3.connect(db_path)
            conn.executescript(
                (ROOT / "engine" / "migrations" / "001-initial.sql").read_text(encoding="utf-8")
            )
            conn.execute(
                """
                INSERT INTO items(
                    item_id, source, external_id, kind, headline, content, canonical_url,
                    published_at, updated_at, first_seen_at, last_seen_at, current_version
                ) VALUES (
                    'arxiv:1', 'arxiv', '1', 'paper', 'Title', 'Abstract', 'https://arxiv.org/abs/1',
                    '2026-07-18T00:00:00Z', '2026-07-18T00:00:00Z',
                    '2026-07-19T00:00:00Z', '2026-07-19T00:00:00Z', 'v1'
                )
                """
            )
            conn.execute(
                "INSERT INTO query_defs VALUES ('q1', 'all:test', '[]', 1, '2026-07-19T00:00:00Z')"
            )
            conn.execute(
                "INSERT INTO item_matches VALUES ('arxiv:1', 'q1', '2026-07-19T00:00:00Z', '2026-07-19T00:00:00Z')"
            )
            conn.execute(
                "INSERT INTO item_tags VALUES ('arxiv:1', 'topic', 'welfare', 'taxonomy.json', '2026-07-19T00:00:00Z')"
            )
            conn.execute(
                "INSERT INTO item_tags VALUES ('arxiv:1', 'arxiv.category', 'cs.AI', 'arxiv', '2026-07-19T00:00:00Z')"
            )
            conn.commit()
            conn.close()

            start, end, backup = db.migrate(db_path, ROOT / "engine" / "migrations")
            self.assertEqual((start, end), (1, 5))
            self.assertIsNotNone(backup)
            migrated = db.connect(db_path)
            try:
                self.assertEqual(migrated.execute("SELECT COUNT(*) FROM items").fetchone()[0], 1)
                self.assertEqual(migrated.execute("SELECT COUNT(*) FROM domain_items").fetchone()[0], 1)
                self.assertEqual(migrated.execute("SELECT COUNT(*) FROM domain_item_matches").fetchone()[0], 1)
                self.assertEqual(migrated.execute("SELECT COUNT(*) FROM domain_item_tags").fetchone()[0], 1)
                self.assertEqual(migrated.execute("SELECT COUNT(*) FROM item_tags").fetchone()[0], 1)
                self.assertEqual(migrated.execute("SELECT COUNT(*) FROM item_links").fetchone()[0], 0)
                row = migrated.execute("SELECT tldr, endorsement_json FROM items").fetchone()
                self.assertEqual(row["tldr"], "")
                self.assertEqual(row["endorsement_json"], "{}")
                self.assertEqual(migrated.execute("PRAGMA foreign_key_check").fetchall(), [])
            finally:
                migrated.close()


class InstanceContractTests(unittest.TestCase):
    def test_interp_domain_config_is_valid(self) -> None:
        instance = load_instance(ROOT / "instances" / "papers")
        domain = load_domain(instance, "interp")
        queries = load_queries(domain)
        rules = compile_rules(load_taxonomy(domain))
        self.assertEqual(instance.sources, ("openalex", "lesswrong"))
        self.assertEqual(instance.embedding_backend, "local")
        self.assertEqual(instance.embedding_model, "allenai/specter2_base")
        self.assertEqual(domain.domain_id, "interp")
        self.assertGreaterEqual(len(queries), 5)
        self.assertEqual({q.source for q in queries}, {"openalex", "lesswrong"})
        tags = topic_tags(
            "Circuit discovery via activation patching and sparse autoencoders",
            "We apply SAEs and activation patching to study induction heads in language models.",
            rules,
        )
        self.assertIn("mechanistic-circuits", tags)
        self.assertIn("sparse-autoencoders-features", tags)
        self.assertIn("causal-intervention-steering", tags)

        unrelated = topic_tags(
            "Efficient vector index updates",
            "A representation for rapidly evolving data with high recall.",
            rules,
        )
        self.assertEqual(unrelated, set())


class TreeAndMidlayerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.db_path = self.root / "papers.db"
        db.initialize(self.db_path, ROOT / "engine" / "migrations")
        self.conn = db.connect(self.db_path)
        self.instance = load_instance(ROOT / "instances" / "papers")
        self.domain = load_domain(self.instance, "interp")
        db.sync_domain(
            self.conn,
            self.domain.domain_id,
            self.domain.name,
            self.domain.description,
            "domains/interp/domain.toml",
            "2026-07-01T00:00:00Z",
        )
        for index in range(10):
            group = "Alpha" if index < 5 else "Beta"
            published_day = 2 + index * 2
            item = NormalizedItem(
                source="test",
                external_id=str(index),
                version="v1",
                kind="document",
                headline=f"{group} study {index}",
                content=f"{group} mechanism and evidence number {index}",
                canonical_url=f"https://example.test/{index}",
                published_at=f"2026-07-{published_day:02d}T00:00:00Z",
                updated_at=f"2026-07-{published_day:02d}T00:00:00Z",
            )
            db.upsert_item(self.conn, item, "2026-07-20T00:00:00Z")
            db.touch_domain_item(
                self.conn, self.domain.domain_id, item.item_id, "2026-07-20T00:00:00Z"
            )
            db.add_domain_tag(
                self.conn,
                self.domain.domain_id,
                item.item_id,
                "topic",
                group.lower(),
                "test",
                "2026-07-20T00:00:00Z",
            )
        self.conn.commit()

    def tearDown(self) -> None:
        self.conn.close()
        self.tempdir.cleanup()

    @staticmethod
    def fake_embeddings(texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.2] if "Alpha" in text else [-1.0, -0.2] for text in texts]

    def test_domain_tree_snapshots_and_activity_report(self) -> None:
        first = build_domain_tree(
            self.conn,
            self.instance,
            self.domain,
            cutoff="2026-07-14T00:00:00Z",
            built_at="2026-07-21T00:00:00Z",
            provider=self.fake_embeddings,
        )
        current = build_domain_tree(
            self.conn,
            self.instance,
            self.domain,
            cutoff="2026-07-21T00:00:00Z",
            built_at="2026-07-21T00:00:00Z",
            provider=self.fake_embeddings,
        )
        self.assertEqual(first.primary, 6)
        self.assertEqual(current.primary, 10)
        self.assertGreaterEqual(current.leaves, 2)
        self.assertEqual(
            self.conn.execute(
                "SELECT COUNT(DISTINCT snapshot_at) FROM tree_snapshots WHERE domain_id = ?",
                (self.domain.domain_id,),
            ).fetchone()[0],
            2,
        )
        report = render_tree_report(
            self.conn,
            self.instance,
            self.domain,
            since=datetime(2026, 7, 14, tzinfo=timezone.utc),
            until=datetime(2026, 7, 21, tzinfo=timezone.utc),
            snapshot_at="2026-07-21T00:00:00Z",
        )
        self.assertIn('<domain_tree domain="interp"', report)
        self.assertIn('since="2026-07-14"', report)
        self.assertIn('since_new="4"', report)
        self.assertIn("<leaf ", report)
        self.assertIn("hist=", report)
        self.assertIn("✦", report)
        self.assertIn("</domain_tree>", report)

    def test_generated_submit_tool_is_an_artifact_gate(self) -> None:
        instance = self.instance.__class__(
            **{
                **self.instance.__dict__,
                "root": self.root,
                "curator_contract": ROOT / "instances" / "papers" / "curator.md",
            }
        )
        dest = export_workbench(
            self.conn,
            instance,
            self.domain,
            snapshot_at="2026-07-21T00:00:00Z",
            body="# workbench",
        )
        draft = dest / "draft.json"
        draft.write_text(
            '{"report":"# Valid report\\n\\nEvidence remains limited.","item_status":[]}',
            encoding="utf-8",
        )
        result = subprocess.run(
            [str(dest / "submit"), "draft.json"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PASS", result.stdout)
        self.assertTrue((dest / "submission.json").exists())


class OpenAlexAndXmlTreeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tempdir.name) / "papers.db"
        db.initialize(self.db_path, ROOT / "engine" / "migrations")
        self.conn = db.connect(self.db_path)
        self.instance = load_instance(ROOT / "instances" / "papers")
        self.domain = load_domain(self.instance, "interp")
        db.sync_domain(
            self.conn,
            self.domain.domain_id,
            self.domain.name,
            self.domain.description,
            "domains/interp/domain.toml",
            "2026-07-01T00:00:00Z",
        )

    def tearDown(self) -> None:
        self.conn.close()
        self.tempdir.cleanup()

    def _inv(self, text: str) -> dict[str, list[int]]:
        inv: dict[str, list[int]] = {}
        for idx, tok in enumerate(text.split()):
            inv.setdefault(tok, []).append(idx)
        return inv

    def test_pure_zenodo_blocked_by_default_and_allowed_passively(self) -> None:
        pure_zen = {
            "id": "https://openalex.org/W9991",
            "ids": {"doi": "https://doi.org/10.5281/zenodo.123456"},
            "type": "article",
            "title": "Sparse Autoencoder Notes on Language Models",
            "abstract_inverted_index": self._inv(
                "We test sparse autoencoder features on language models and https://github.com/org/repo"
            ),
            "publication_date": "2026-07-10",
            "updated_date": "2026-07-10",
            "cited_by_count": 0,
            "referenced_works": ["https://openalex.org/W1000"],
            "primary_location": {
                "landing_page_url": "https://zenodo.org/records/123456",
                "source": {"display_name": "Zenodo (CERN European Organization for Nuclear Research)"},
            },
            "locations": [
                {
                    "landing_page_url": "https://zenodo.org/records/123456",
                    "source": {"display_name": "Zenodo (CERN European Organization for Nuclear Research)"},
                }
            ],
        }
        self.assertTrue(is_pure_zenodo(pure_zen))
        self.assertIsNone(normalize_work(pure_zen, allow_pure_zenodo=False))

        passive_item = normalize_work(pure_zen, allow_pure_zenodo=True, passive=True)
        self.assertIsNotNone(passive_item)
        assert passive_item is not None
        self.assertTrue(passive_item.metadata.get("passive_ingest"))
        self.assertEqual(passive_item.endorsement["code_urls"], ["https://github.com/org/repo"])
        self.assertIsNone(passive_item.endorsement["peer_review"])

        arxiv_zen = dict(pure_zen)
        arxiv_zen["ids"] = {
            "doi": "https://doi.org/10.5281/zenodo.123456",
            "arxiv": "https://arxiv.org/abs/2607.12345",
        }
        self.assertFalse(is_pure_zenodo(arxiv_zen))
        self.assertIsNotNone(normalize_work(arxiv_zen, allow_pure_zenodo=False))

    def test_hybrid_graph_and_xml_tldr_endorsement(self) -> None:
        items = [
            NormalizedItem(
                source="openalex",
                external_id="W1",
                version="v1",
                kind="paper",
                headline="Landmark Circuit Paper",
                content="Circuit discovery in language models.",
                canonical_url="https://arxiv.org/abs/2606.00001",
                published_at="2026-06-10T00:00:00Z",
                updated_at="2026-06-10T00:00:00Z",
                tldr="A landmark circuit discovery method.",
                endorsement={
                    "cited_by_count": 25,
                    "venue": "NeurIPS",
                    "lw_score": None,
                    "lw_comments": None,
                    "code_urls": ["https://github.com/a/b"],
                    "peer_review": None,
                },
                links=(ItemLink(dst_ref="openalex:W900", link_type="citation"),),
            ),
            NormalizedItem(
                source="openalex",
                external_id="W2",
                version="v1",
                kind="paper",
                headline="Followup Circuit Paper",
                content="Followup on circuit discovery in language models.",
                canonical_url="https://arxiv.org/abs/2607.00002",
                published_at="2026-07-18T00:00:00Z",
                updated_at="2026-07-18T00:00:00Z",
                tldr="Follows up with cleaner ablations.",
                endorsement={
                    "cited_by_count": 0,
                    "venue": "arXiv (Cornell University)",
                    "lw_score": None,
                    "lw_comments": None,
                    "code_urls": [],
                    "peer_review": None,
                },
                links=(
                    ItemLink(dst_ref="openalex:W1", link_type="citation"),
                    ItemLink(dst_ref="openalex:W900", link_type="citation"),
                ),
            ),
            NormalizedItem(
                source="lesswrong",
                external_id="P1",
                version="v1",
                kind="blog",
                headline="Critique of Circuit Paper",
                content="Testing circuit discovery edge cases.",
                canonical_url="https://www.lesswrong.com/posts/P1/test",
                published_at="2026-07-19T00:00:00Z",
                updated_at="2026-07-19T00:00:00Z",
                endorsement={
                    "cited_by_count": 0,
                    "venue": "LessWrong",
                    "lw_score": 42,
                    "lw_comments": 15,
                    "code_urls": [],
                    "peer_review": None,
                },
                links=(ItemLink(dst_ref="openalex:W1", link_type="hyperlink"),),
            ),
        ]
        for it in items:
            db.upsert_item(self.conn, it, "2026-07-20T00:00:00Z")
            db.touch_domain_item(self.conn, self.domain.domain_id, it.item_id, "2026-07-20T00:00:00Z")
        self.conn.commit()

        rows = load_domain_items(self.conn, self.instance, self.domain.domain_id, "2026-07-21T00:00:00Z")
        ids, edges = build_similarity_graph(
            self.conn,
            self.instance,
            self.domain,
            rows,
            embedded_at="2026-07-21T00:00:00Z",
            provider=lambda texts: [[1.0, 0.0], [0.9, 0.1], [-0.5, 0.8]][: len(texts)],
        )
        self.assertEqual(len(ids), 3)
        self.assertTrue(any(w > 0.1 for _, _, w in edges))

        build_domain_tree(
            self.conn,
            self.instance,
            self.domain,
            cutoff="2026-07-14T00:00:00Z",
            built_at="2026-07-21T00:00:00Z",
            provider=lambda texts: [[1.0, 0.0] for _ in texts],
        )
        build_domain_tree(
            self.conn,
            self.instance,
            self.domain,
            cutoff="2026-07-21T00:00:00Z",
            built_at="2026-07-21T00:00:00Z",
            provider=lambda texts: [[1.0, 0.0], [0.9, 0.1], [-0.5, 0.8]][: len(texts)],
        )
        sal = compute_domain_salience(
            self.conn,
            self.instance,
            self.domain,
            snapshot_at="2026-07-21T00:00:00Z",
            scored_at="2026-07-21T00:00:00Z",
        )
        self.assertGreaterEqual(sal.landmarks, 1)
        xml = render_tree_report(
            self.conn,
            self.instance,
            self.domain,
            since=datetime(2026, 7, 14, tzinfo=timezone.utc),
            until=datetime(2026, 7, 21, tzinfo=timezone.utc),
            snapshot_at="2026-07-21T00:00:00Z",
        )
        self.assertIn("Landmark Circuit Paper — A landmark circuit discovery method.", xml)
        self.assertIn("in:2|cite:25|code|NeurIPS", xml)
        self.assertIn("lw:42/15c", xml)
        self.assertIn('since_new="2"', xml)


class SalienceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.db_path = self.root / "papers.db"
        db.initialize(self.db_path, ROOT / "engine" / "migrations")
        self.conn = db.connect(self.db_path)
        self.instance = load_instance(ROOT / "instances" / "papers")
        self.domain = load_domain(self.instance, "interp")
        db.sync_domain(
            self.conn,
            self.domain.domain_id,
            self.domain.name,
            self.domain.description,
            "domains/interp/domain.toml",
            "2026-12-14T00:00:00Z",
        )
        self.conn.commit()

    def tearDown(self) -> None:
        self.conn.close()
        self.tempdir.cleanup()

    def _insert_item(
        self,
        item_id: str,
        *,
        kind: str = "paper",
        headline: str = "Paper",
        published_at: str = "2026-09-01T00:00:00Z",
        endorsement: dict | None = None,
        links: tuple[str, ...] = (),
        cluster_id: str = "c0001",
    ) -> None:
        source, ext = item_id.split(":", 1)
        item = NormalizedItem(
            source=source,
            external_id=ext,
            version="v1",
            kind=kind,
            headline=headline,
            content=f"Abstract for {headline}",
            canonical_url=f"https://example.org/{ext}",
            published_at=published_at,
            updated_at=published_at,
            authors=(Author("A. Author"),),
            endorsement=endorsement or {},
            links=tuple(ItemLink(dst, "citation") for dst in links),
        )
        db.upsert_item(self.conn, item, "2026-12-14T00:00:00Z")
        db.touch_domain_item(self.conn, self.domain.domain_id, item_id, "2026-12-14T00:00:00Z")
        self.conn.execute(
            """
            INSERT OR IGNORE INTO tree_snapshots(
                domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at
            ) VALUES (?, '2026-12-14T00:00:00Z', ?, NULL, 1, 'mech(1)', '2026-12-14T00:00:00Z')
            """,
            (self.domain.domain_id, cluster_id),
        )
        self.conn.execute(
            """
            INSERT INTO tree_snapshot_members(
                domain_id, snapshot_at, cluster_id, item_id, role
            ) VALUES (?, '2026-12-14T00:00:00Z', ?, ?, 'primary')
            """,
            (self.domain.domain_id, cluster_id, item_id),
        )

    def test_venue_whitelist_rejects_preprints_and_accepts_peer_reviewed(self) -> None:
        for pre in (
            "Research Square",
            "bioRxiv (Cold Spring Harbor Laboratory)",
            "Preprints.org",
            "Figshare",
            "Open Science Framework",
            "arXiv",
            "HAL",
        ):
            self.assertTrue(is_preprint_repo(pre), pre)
            self.assertFalse(is_peer_reviewed_venue(pre, peer_review=True), pre)

        for venue in (
            "International Conference on Machine Learning",
            "Underline Science Inc.",
            "Transactions on machine learning research",
            "NeurIPS 2026",
        ):
            self.assertFalse(is_preprint_repo(venue), venue)
            self.assertTrue(is_peer_reviewed_venue(venue), venue)

    def test_citerank_rcr_and_challenger_rrf_isolation(self) -> None:
        import json

        # Small niche cluster c0001: one living landmark cited by fresh papers, one stale old paper
        self._insert_item(
            "openalex:W_OLD_STALE",
            headline="Old Uncited Paper",
            published_at="2026-06-01T00:00:00Z",
            endorsement={"cited_by_count": 6, "venue": "Research Square"},
            cluster_id="c0001",
        )
        self._insert_item(
            "openalex:W_LIVING",
            headline="Living Niche Landmark",
            published_at="2026-08-01T00:00:00Z",
            endorsement={"cited_by_count": 6, "venue": "Transactions on machine learning research"},
            cluster_id="c0001",
        )
        # Fresh challenger A: cites living landmark + shares refs + has code
        self._insert_item(
            "openalex:W_CHALL_STRONG",
            headline="Strong Fresh Challenger",
            published_at="2026-12-01T00:00:00Z",
            endorsement={"cited_by_count": 0, "code_urls": ["https://github.com/a/b"], "venue": "arXiv"},
            links=("openalex:W_LIVING", "openalex:REF_SHARED_1"),
            cluster_id="c0001",
        )
        # Fresh challenger B: cites living landmark + shares ref, no code
        self._insert_item(
            "openalex:W_CHALL_MID",
            headline="Mid Fresh Challenger",
            published_at="2026-12-05T00:00:00Z",
            endorsement={"cited_by_count": 0, "venue": "Preprints.org"},
            links=("openalex:W_LIVING", "openalex:REF_SHARED_1"),
            cluster_id="c0001",
        )
        # Fresh challenger C: no landmark cite, no shared ref, no code
        self._insert_item(
            "openalex:W_CHALL_WEAK",
            headline="Weak Fresh Challenger",
            published_at="2026-12-10T00:00:00Z",
            endorsement={"cited_by_count": 0, "venue": "bioRxiv (Cold Spring Harbor Laboratory)"},
            links=("openalex:REF_ISOLATED",),
            cluster_id="c0001",
        )

        # High-volume cluster c0002 with a 200-citation giant must NOT drown c0001's landmark
        self._insert_item(
            "openalex:W_GIANT",
            headline="Giant Hot Cluster Landmark",
            published_at="2026-07-01T00:00:00Z",
            endorsement={"cited_by_count": 200, "venue": "International Conference on Machine Learning"},
            cluster_id="c0002",
        )
        self._insert_item(
            "openalex:W_HOT_CITER",
            headline="Hot Cluster Paper",
            published_at="2026-12-02T00:00:00Z",
            endorsement={"cited_by_count": 20, "venue": "arXiv"},
            links=("openalex:W_GIANT",),
            cluster_id="c0002",
        )
        self.conn.commit()

        res = compute_domain_salience(
            self.conn,
            self.instance,
            self.domain,
            snapshot_at="2026-12-14T00:00:00Z",
            scored_at="2026-12-14T00:00:00Z",
        )
        self.conn.commit()
        self.assertEqual(res.total, 7)

        rows = {
            r["item_id"]: r
            for r in self.conn.execute(
                "SELECT * FROM item_salience WHERE domain_id = ? AND snapshot_at = ?",
                (self.domain.domain_id, "2026-12-14T00:00:00Z"),
            ).fetchall()
        }
        self.assertEqual(rows["openalex:W_LIVING"]["role"], "landmark")
        self.assertEqual(rows["openalex:W_GIANT"]["role"], "landmark")
        self.assertGreater(
            rows["openalex:W_LIVING"]["landmark_score"],
            rows["openalex:W_OLD_STALE"]["landmark_score"],
        )
        self.assertFalse(json.loads(rows["openalex:W_OLD_STALE"]["features_json"])["has_peer_review"])
        self.assertTrue(json.loads(rows["openalex:W_LIVING"]["features_json"])["has_peer_review"])

        # Challenger ordering by RRF: STRONG > MID > WEAK
        self.assertEqual(rows["openalex:W_CHALL_STRONG"]["role"], "challenger")
        self.assertEqual(rows["openalex:W_CHALL_MID"]["role"], "challenger")
        self.assertEqual(rows["openalex:W_CHALL_WEAK"]["role"], "challenger")
        self.assertGreater(
            rows["openalex:W_CHALL_STRONG"]["challenger_score"],
            rows["openalex:W_CHALL_MID"]["challenger_score"],
        )
        self.assertGreater(
            rows["openalex:W_CHALL_MID"]["challenger_score"],
            rows["openalex:W_CHALL_WEAK"]["challenger_score"],
        )

        xml = render_tree_report(
            self.conn,
            self.instance,
            self.domain,
            since=datetime(2026, 12, 7, tzinfo=timezone.utc),
            until=datetime(2026, 12, 14, tzinfo=timezone.utc),
            snapshot_at="2026-12-14T00:00:00Z",
        )
        self.assertIn("★", xml)
        self.assertIn("Living Niche Landmark", xml)
        self.assertIn("|TMLR]", xml)
        self.assertIn("|ICML]", xml)
        self.assertIn("✦", xml)
        self.assertIn("Weak Fresh Challenger", xml)
        self.assertNotIn("Research Square", xml)
        self.assertNotIn("bioRxiv", xml)

    def test_ignore_soft_attenuation_folding_and_landmark_exemption(self) -> None:
        # Build a parent topic c0000 with three leaves:
        # 1. c0010 (active normal cluster with landmark W_ACTIVE_LM)
        # 2. c0020 (4 items: 3 ignored + 1 new unlinked noise item => ratio 0.75 => folded <ignored>)
        # 3. c0030 (4 items: 2 ignored + 2 normal => ratio 0.50 => NOT folded, stays <leaf>)
        # 4. c0040 (4 items: 3 ignored + 1 fresh item citing W_ACTIVE_LM => exempted from folding)
        self.conn.execute(
            """
            INSERT INTO tree_snapshots(
                domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at
            ) VALUES (?, '2026-12-14T00:00:00Z', 'c0000', NULL, 0, 'root(1)', '2026-12-14T00:00:00Z')
            """,
            (self.domain.domain_id,),
        )
        for cid, summary in (
            ("c0010", "circuits(1)"),
            ("c0020", "soil(1) carbon(1)"),
            ("c0030", "mixed(1)"),
            ("c0040", "exempt(1)"),
        ):
            self.conn.execute(
                """
                INSERT INTO tree_snapshots(
                    domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at
                ) VALUES (?, '2026-12-14T00:00:00Z', ?, 'c0000', 1, ?, '2026-12-14T00:00:00Z')
                """,
                (self.domain.domain_id, cid, summary),
            )

        self._insert_item(
            "openalex:W_ACTIVE_LM",
            headline="Active Circuit Landmark",
            published_at="2026-08-01T00:00:00Z",
            endorsement={"cited_by_count": 20, "venue": "ICML"},
            cluster_id="c0010",
        )
        # c0020: 3 ignored old items + 1 fresh noise item
        for k in range(3):
            iid = f"openalex:W_SOIL_{k}"
            self._insert_item(
                iid,
                headline=f"Soil Carbon Noise {k}",
                published_at="2026-09-01T00:00:00Z",
                cluster_id="c0020",
            )
            db.add_domain_tag(
                self.conn,
                self.domain.domain_id,
                iid,
                "curation",
                "ignored",
                "cluster:c0020@2026-12-07",
                "2026-12-14T00:00:00Z",
            )
        self._insert_item(
            "openalex:W_SOIL_NEW",
            headline="Brand New Soil Paper",
            published_at="2026-12-12T00:00:00Z",
            cluster_id="c0020",
        )

        # c0030: 2 ignored + 2 normal (50% < 75%)
        for k in range(2):
            iid = f"openalex:W_MIX_IGN_{k}"
            self._insert_item(
                iid,
                headline=f"Mixed Ignored {k}",
                published_at="2026-09-01T00:00:00Z",
                cluster_id="c0030",
            )
            db.add_domain_tag(
                self.conn,
                self.domain.domain_id,
                iid,
                "curation",
                "ignored",
                "cluster:c0030@2026-12-07",
                "2026-12-14T00:00:00Z",
            )
        for k in range(2):
            self._insert_item(
                f"openalex:W_MIX_OK_{k}",
                headline=f"Mixed Valid {k}",
                published_at="2026-12-11T00:00:00Z",
                cluster_id="c0030",
            )

        # c0040: 3 ignored + 1 fresh item citing W_ACTIVE_LM => exempted
        for k in range(3):
            iid = f"openalex:W_EX_IGN_{k}"
            self._insert_item(
                iid,
                headline=f"Exempt Old Noise {k}",
                published_at="2026-09-01T00:00:00Z",
                cluster_id="c0040",
            )
            db.add_domain_tag(
                self.conn,
                self.domain.domain_id,
                iid,
                "curation",
                "ignored",
                "cluster:c0040@2026-12-07",
                "2026-12-14T00:00:00Z",
            )
        self._insert_item(
            "openalex:W_EX_CITER",
            headline="Fresh Paper Citing Active Landmark",
            published_at="2026-12-12T00:00:00Z",
            links=("openalex:W_ACTIVE_LM",),
            cluster_id="c0040",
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
        self.assertIn('<ignored n="4" items="c0020(', xml)
        self.assertNotIn("Brand New Soil Paper", xml)
        self.assertIn('<leaf id="c0030"', xml)
        self.assertIn('<leaf id="c0040"', xml)
        self.assertIn("Fresh Paper Citing Active Landmark", xml)

    def test_pin_keeps_cold_leaf_visible_with_pinned_attr(self) -> None:
        self.conn.execute(
            """
            INSERT INTO tree_snapshots(
                domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at
            ) VALUES (?, '2026-12-14T00:00:00Z', 'c0000', NULL, 0, 'root(1)', '2026-12-14T00:00:00Z')
            """,
            (self.domain.domain_id,),
        )
        # Create 31 recent leaves so strong_n + mid_n (30) fills up, pushing old c0099 into <cold>.
        for idx in range(1, 32):
            cid = f"c{idx:04d}"
            self.conn.execute(
                """
                INSERT INTO tree_snapshots(
                    domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at
                ) VALUES (?, '2026-12-14T00:00:00Z', ?, 'c0000', 1, 'recent(1)', '2026-12-14T00:00:00Z')
                """,
                (self.domain.domain_id, cid),
            )
            self._insert_item(
                f"openalex:W_RECENT_{idx}",
                headline=f"Recent Paper {idx}",
                published_at="2026-12-01T00:00:00Z",
                endorsement={"cited_by_count": 10},
                cluster_id=cid,
            )

        self.conn.execute(
            """
            INSERT INTO tree_snapshots(
                domain_id, snapshot_at, cluster_id, parent_cluster_id, level, summary, built_at
            ) VALUES (?, '2026-12-14T00:00:00Z', 'c0099', 'c0000', 1, 'jlens(1)', '2026-12-14T00:00:00Z')
            """,
            (self.domain.domain_id,),
        )
        self._insert_item(
            "lesswrong:PIN_TARGET",
            headline="Quiet Gems Worth Revisiting",
            published_at="2025-01-01T00:00:00Z",
            cluster_id="c0099",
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

        xml_unpinned = render_tree_report(
            self.conn,
            self.instance,
            self.domain,
            since=datetime(2026, 12, 7, tzinfo=timezone.utc),
            until=datetime(2026, 12, 14, tzinfo=timezone.utc),
            snapshot_at="2026-12-14T00:00:00Z",
        )
        self.assertNotIn('<leaf id="c0099"', xml_unpinned)
        self.assertIn("c0099(", xml_unpinned)

        db.add_domain_tag(
            self.conn,
            self.domain.domain_id,
            "lesswrong:PIN_TARGET",
            "curation",
            "pinned",
            "cluster:c0099@2026-12-14",
            "2026-12-14T00:00:00Z",
        )
        self.conn.commit()

        xml_pinned = render_tree_report(
            self.conn,
            self.instance,
            self.domain,
            since=datetime(2026, 12, 7, tzinfo=timezone.utc),
            until=datetime(2026, 12, 14, tzinfo=timezone.utc),
            snapshot_at="2026-12-14T00:00:00Z",
        )
        self.assertIn('<leaf id="c0099"', xml_pinned)
        self.assertIn('pinned="1"', xml_pinned)
        self.assertIn("Quiet Gems Worth Revisiting", xml_pinned)

        self.conn.execute(
            """
            DELETE FROM domain_item_tags
            WHERE domain_id = ? AND namespace = 'curation' AND tag = 'pinned'
            """,
            (self.domain.domain_id,),
        )
        self.conn.commit()

        xml_reverted = render_tree_report(
            self.conn,
            self.instance,
            self.domain,
            since=datetime(2026, 12, 7, tzinfo=timezone.utc),
            until=datetime(2026, 12, 14, tzinfo=timezone.utc),
            snapshot_at="2026-12-14T00:00:00Z",
        )
        self.assertNotIn('<leaf id="c0099"', xml_reverted)
        self.assertNotIn('pinned="1"', xml_reverted)


if __name__ == "__main__":
    unittest.main()
