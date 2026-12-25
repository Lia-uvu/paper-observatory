# paper-observatory

**A local-first literature observatory for tracking, clustering, and mapping research fields**

`paper-observatory` collects scholarly metadata from public sources into a single local SQLite database, builds time-bounded topic trees, and separates established papers from recent challengers—all without calling an LLM on every incoming abstract.

It is built for following a fast-moving field closely without drowning in daily feeds or mixing up abstract-level screening with full-text verification.

## How a paper moves through the system

```text
OpenAlex / LessWrong / arXiv
  ──► normalized item cards + versions + FTS   (SQLite, deterministic)
  ──► hybrid graph (SPECTER2 + citations + bibliographic coupling)
  ──► recursive Leiden topic tree + weekly snapshots
  ──► dual-lane salience (landmark vs. challenger via CiteRank / RCR / RRF)
  ──► multi-scale XML domain tree + optional scan / inspect / pack-read / curator
```

When you run `fetch`, source adapters normalize papers and posts into shared item cards in SQLite with full-text search (FTS) and explicit timestamps (`published_at`, `updated_at`, `first_seen_at`) so discovery time is never confused with publication time. Query hits, tags, and curation states carry a `domain_id` scope, keeping one shared database across multiple domains.

To organize hundreds or thousands of items without letting early clustering mistakes compound, the `tree` stage builds a hybrid similarity graph combining local `allenai/specter2_base` embeddings, direct citations/hyperlinks, bibliographic coupling, and co-citation. Recursive Leiden clustering only splits a branch when modularity exceeds a rewired null model, and each run saves an immutable snapshot so cross-period comparisons track member overlap instead of unstable cluster IDs.

Inside each branch, `salience` ranks papers along two separate axes instead of one popularity score. Established `landmark` papers surface through CiteRank, within-cluster relative citation rate, peer-review signals, and LessWrong community engagement; recent `challenger` papers are judged on whether they cite landmarks, share bibliographies with active peers, ship code, or spark debate. Reciprocal Rank Fusion (RRF) merges those signals deterministically.

At the top layer, `treesnap` renders the archive into a compact, multi-scale XML snapshot where active and pinned branches expand while quiet or ignored branches fold neatly out of the way—with cross-topic bridges highlighted at the bottom. From there you can either read the map directly, export plain-text `scan` / `inspect` / `pack-read` bundles for deeper review, or run the blank-slate curator behind a `submission.json` validation gate.

## Repository layout

The codebase separates generic engine mechanics from instance-specific adapters and domain rules, with horizontal isolation and vertical pure-core boundaries enforced by AST tests in `tests/test_architecture_invariants.py`.

| Path | Responsibility |
| --- | --- |
| `engine/src/observatory/sources/` | Deterministic adapters for OpenAlex, LessWrong, arXiv, Semantic Scholar, and on-demand full-text/comment fetches |
| `engine/src/observatory/db.py`, `config.py` | SQLite schema/migrations and instance/domain configuration (`INFRA_CORE`) |
| `engine/src/observatory/embedding.py`, `tree.py` | Content-hash-cached embeddings, hybrid graph, and recursive Leiden snapshots |
| `engine/src/observatory/salience_core.py`, `salience.py` | Pure dual-lane salience math (`PURE_CORE`) and SQLite persistence wrapper |
| `engine/src/observatory/treesnap_core.py`, `treesnap.py` | Pure multi-scale XML renderer (`PURE_CORE`) and snapshot loader wrapper |
| `engine/src/observatory/renderers/`, `submitcheck.py`, `curation.py` | Workbench/editorial bundle renderers and submission artifact gate |
| `engine/src/observatory/cli.py`, `bin/observatory` | CLI entrypoint |
| `instances/papers/` | Papers instance config, curator contract, and `interp` domain rules |
| `tests/` | Engine, database, migration, pure-core, and architecture invariant tests |

Local runtime data (`instances/*/data/*`), mutable workbenches (`instances/*/workbench/*`), personal reading notes, and editorial docs are gitignored and never leave your machine.

## Setup and basic usage

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env   # optional: only needed if using an external embedding endpoint
```

Initialize the database, fetch items, build a snapshot tree, and score salience:

```sh
./bin/observatory init instances/papers
./bin/observatory fetch instances/papers interp
./bin/observatory retag instances/papers interp
./bin/observatory tree instances/papers interp --until 2026-12-04 --backfill-weeks 5 --report
./bin/observatory salience instances/papers interp
./bin/observatory workbench instances/papers interp --days 7 --write
./bin/observatory search instances/papers 'activation patching' --domain interp
```

Run the test suite:

```sh
.venv/bin/python -m unittest discover -s tests -v
```

Schema upgrades are always explicit—`./bin/observatory migrate instances/papers` backs up the database beside the original before bumping `PRAGMA user_version`, and ordinary `fetch` calls never migrate silently.

## Attribution

Thank you to arXiv, OpenAlex, Semantic Scholar, and LessWrong for open access to scholarly metadata.

## License

[MIT](LICENSE)
