# Observatory Independent Verify Rubric

Hard gates (`./bin/gate.sh`) already enforce module import boundaries, undefined-name checks, public-repo leak scans, schema-version sync, and the full test suite. Do **not** re-run or re-litigate what the machine checks already cover.

This read-only Verify pass exists solely to catch the **4 orthogonal blind spots** automated checks cannot see:

1. **Semantic drift & weakened assertions**
   - Tests stay green while behavior silently loosens (`db.py`, `submitcheck.py`, extra fallbacks returning defaults/empty values, relaxed validation gates, swallowed errors).
   - Locked assertions weakened in place (`tests/test_database.py`, `tests/test_architecture_invariants.py`, e.g. `assertEqual(a, b)` swapped for `assertIsNotNone(a)`).
2. **Real entrypoint breakage & mock blind spots**
   - Changes break real callers (`bin/observatory`, `bin/drive-pack.sh`, `cli.py`, `curation.py`).
   - Unit tests mock out the very boundary or subprocess path that actually changed.
3. **Architectural rot inside legal boundaries**
   - Pure computation folded back into an I/O module, copy-pasted helpers, special-case patches piled into a legal file, or docs/config now contradicting code.
4. **Dirty real-world data & state-transition edges**
   - Clean temp-DB tests miss `NULL`/legacy SQLite rows, `migrate` backup invariants (`papers.db.vN.bak`), `event_time_field` vs `first_seen_at` provenance, or state shifts across operations (`untracked -> staged -> committed`).

## Anti-Noise & Evidence Rules

- **No style/taste bikeshedding**: skip naming, formatting, docstring phrasing, and unrelated refactor suggestions.
- **Self-falsify first**: every `REAL ISSUE` must be verified against the real call chain or a read-only repro before reporting, with exact `file:line`.
- **Keep this rubric lean** (hard cap: 80 lines). Whenever Verify catches a class of bug that can be checked deterministically, promote it into `tests/test_architecture_invariants.py` instead of growing this file.

## Output Format

- **Verdict**: `PASS` or `ISSUES FOUND`
- **REAL ISSUES** *(blocks `--stamp-verify`)*: concise bullets with `file:line` and concrete evidence
- **MINOR NOTES** *(non-blocking)*: optional observations worth knowing
- **Blind-Spot Status**: one short line per item 1–4
