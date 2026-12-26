"""Executable architecture and schema-sync invariants for Observatory.

Mirrors Neroli's AST-based horizontal domain isolation, vertical Red/Green
dependency boundaries, and static undefined-name checks.
"""
from __future__ import annotations

import ast
import builtins
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = ROOT / "engine"
SRC_DIR = ENGINE_DIR / "src" / "observatory"
sys.path.insert(0, str(ENGINE_DIR / "src"))

from observatory import db  # noqa: E402


PURE_CORE = frozenset({
    "models",
    "salience_core",
    "submitcheck",
    "tagging",
    "treesnap_core",
})

INFRA_CORE = frozenset({
    "config",
    "db",
})

SHARED_CORE = PURE_CORE | INFRA_CORE

FORBIDDEN_PURE_IO_IMPORTS = frozenset({
    "sqlite3",
    "urllib",
    "http",
    "requests",
    "httpx",
    "socket",
    "subprocess",
    "shutil",
    "pathlib",
    "os",
})

ORCHESTRATORS = frozenset({
    "cli",
    "curation",
})

DOMAINS: dict[str, frozenset[str]] = {
    "ingest": frozenset({"sources"}),
    "index": frozenset({"embedding", "tree", "salience"}),
    "midlayer": frozenset({"treesnap", "renderers", "submitcheck"}),
}

ALLOWED_CROSS_DOMAIN: frozenset[tuple[str, str]] = frozenset()

MODULE_TO_DOMAIN: dict[str, str] = {
    mod: domain for domain, mods in DOMAINS.items() for mod in mods
}

_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins)) | frozenset({
    "__name__",
    "__file__",
    "__doc__",
    "__package__",
    "__spec__",
    "__all__",
    "__annotations__",
    "__cached__",
    "__loader__",
    "__path__",
    "__builtins__",
})


def _collect_pattern_names(pat: ast.AST, out: set[str]) -> None:
    if isinstance(pat, ast.MatchAs):
        if pat.name:
            out.add(pat.name)
        if pat.pattern is not None:
            _collect_pattern_names(pat.pattern, out)
    elif isinstance(pat, ast.MatchStar):
        if pat.name:
            out.add(pat.name)
    elif isinstance(pat, ast.MatchMapping):
        if pat.rest:
            out.add(pat.rest)
        for p in pat.patterns:
            _collect_pattern_names(p, out)
    elif isinstance(pat, (ast.MatchSequence, ast.MatchOr)):
        for p in pat.patterns:
            _collect_pattern_names(p, out)
    elif isinstance(pat, ast.MatchClass):
        for p in pat.patterns:
            _collect_pattern_names(p, out)
        for p in pat.kwd_patterns:
            _collect_pattern_names(p, out)


def _is_type_checking_guard(test: ast.expr) -> bool:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if (
        isinstance(test, ast.Attribute)
        and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name)
    ):
        return True
    return False


def _collect_target_names(node: ast.AST, out: set[str]) -> None:
    if isinstance(node, ast.Name):
        out.add(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            _collect_target_names(elt, out)
    elif isinstance(node, ast.Starred):
        _collect_target_names(node.value, out)


def _find_undefined_names(py_file: Path) -> list[tuple[int, str]]:
    """Return sorted ``(lineno, name)`` pairs for unresolved name loads in ``py_file``."""
    source = py_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_file))
    future_annotations = any(
        isinstance(stmt, ast.ImportFrom)
        and stmt.module == "__future__"
        and any(a.name == "annotations" for a in stmt.names)
        for stmt in tree.body
    )

    def _bound_in_body(stmts: list[ast.stmt]) -> tuple[set[str], set[str], bool]:
        bound: set[str] = set()
        globals_decl: set[str] = set()
        has_star = False

        def _walk_stmt(s: ast.AST) -> None:
            nonlocal has_star
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(s.name)
                return
            if isinstance(s, ast.Lambda):
                return
            if isinstance(s, (ast.Import, ast.ImportFrom)):
                for a in s.names:
                    if a.name == "*":
                        has_star = True
                    else:
                        bound.add((a.asname or a.name).split(".")[0])
                return
            if isinstance(s, ast.Global):
                globals_decl.update(s.names)
                return
            if isinstance(s, ast.Nonlocal):
                globals_decl.update(s.names)
                return
            if isinstance(s, ast.Assign):
                for t in s.targets:
                    _collect_target_names(t, bound)
            elif isinstance(s, ast.AnnAssign):
                if s.target and (s.value is not None or isinstance(s.target, ast.Name)):
                    _collect_target_names(s.target, bound)
            elif isinstance(s, ast.AugAssign):
                # AugAssign loads before storing; it does not introduce a new binding.
                pass
            elif isinstance(s, (ast.For, ast.AsyncFor)):
                _collect_target_names(s.target, bound)
            elif isinstance(s, (ast.With, ast.AsyncWith)):
                for item in s.items:
                    if item.optional_vars is not None:
                        _collect_target_names(item.optional_vars, bound)
            elif isinstance(s, ast.ExceptHandler):
                # Exception alias is scoped solely to handler.body and deleted on exit.
                pass
            elif isinstance(s, ast.Match):
                for case in s.cases:
                    _collect_pattern_names(case.pattern, bound)
            elif isinstance(s, ast.NamedExpr):
                _collect_target_names(s.target, bound)
            elif isinstance(s, ast.If) and _is_type_checking_guard(s.test):
                for child in s.orelse:
                    _walk_stmt(child)
                return
            for child in ast.iter_child_nodes(s):
                if isinstance(child, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                    # Python 3.8+ leaks walrus targets inside comprehensions to enclosing scope.
                    for sub in ast.walk(child):
                        if isinstance(sub, ast.NamedExpr):
                            _collect_target_names(sub.target, bound)
                    continue
                _walk_stmt(child)

        for st in stmts:
            _walk_stmt(st)
        return bound - globals_decl, globals_decl, has_star

    undefined: list[tuple[int, str]] = []
    module_bound, _, module_has_star = _bound_in_body(tree.body)
    if module_has_star:
        return []

    def _visit_expr(node: ast.AST | None, scopes: list[set[str]]) -> None:
        if node is None:
            return
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                if node.id not in _BUILTIN_NAMES and not any(node.id in sc for sc in scopes):
                    undefined.append((node.lineno, node.id))
            return
        if isinstance(node, ast.Lambda):
            arg_names: set[str] = set()
            for d in node.args.defaults:
                _visit_expr(d, scopes)
            for d in node.args.kw_defaults:
                _visit_expr(d, scopes)
            for a in (
                node.args.posonlyargs
                + node.args.args
                + node.args.kwonlyargs
                + ([node.args.vararg] if node.args.vararg else [])
                + ([node.args.kwarg] if node.args.kwarg else [])
            ):
                arg_names.add(a.arg)
            _visit_expr(node.body, [*scopes, arg_names])
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            cur_scopes = list(scopes)
            for gen in node.generators:
                _visit_expr(gen.iter, cur_scopes)
                t_names: set[str] = set()
                _collect_target_names(gen.target, t_names)
                cur_scopes = [*cur_scopes, t_names]
                for cond in gen.ifs:
                    walrus: set[str] = set()
                    for sub in ast.walk(cond):
                        if isinstance(sub, ast.NamedExpr):
                            _collect_target_names(sub.target, walrus)
                    if walrus:
                        cur_scopes = [*cur_scopes, walrus]
                    _visit_expr(cond, cur_scopes)
            if isinstance(node, ast.DictComp):
                _visit_expr(node.key, cur_scopes)
                _visit_expr(node.value, cur_scopes)
            else:
                _visit_expr(node.elt, cur_scopes)
            return
        for child in ast.iter_child_nodes(node):
            _visit_expr(child, scopes)

    def _visit_stmts(
        stmts: list[ast.stmt],
        scopes: list[set[str]],
        *,
        in_class: bool = False,
    ) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.If) and _is_type_checking_guard(stmt.test):
                _visit_stmts(stmt.orelse, scopes, in_class=in_class)
                continue
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in stmt.decorator_list:
                    _visit_expr(dec, scopes)
                for d in stmt.args.defaults:
                    _visit_expr(d, scopes)
                for d in stmt.args.kw_defaults:
                    _visit_expr(d, scopes)
                if not future_annotations:
                    for a in (
                        stmt.args.posonlyargs
                        + stmt.args.args
                        + stmt.args.kwonlyargs
                        + ([stmt.args.vararg] if stmt.args.vararg else [])
                        + ([stmt.args.kwarg] if stmt.args.kwarg else [])
                    ):
                        _visit_expr(a.annotation, scopes)
                    _visit_expr(stmt.returns, scopes)
                arg_names: set[str] = set()
                for a in (
                    stmt.args.posonlyargs
                    + stmt.args.args
                    + stmt.args.kwonlyargs
                    + ([stmt.args.vararg] if stmt.args.vararg else [])
                    + ([stmt.args.kwarg] if stmt.args.kwarg else [])
                ):
                    arg_names.add(a.arg)
                fn_bound, _, _ = _bound_in_body(stmt.body)
                # Methods inside a class do not see class-body namespace directly.
                enclosing = scopes[:-1] if in_class else scopes
                _visit_stmts(stmt.body, [*enclosing, arg_names | fn_bound], in_class=False)
                continue
            if isinstance(stmt, ast.ClassDef):
                for dec in stmt.decorator_list:
                    _visit_expr(dec, scopes)
                for b in stmt.bases:
                    _visit_expr(b, scopes)
                for kw in stmt.keywords:
                    _visit_expr(kw.value, scopes)
                cls_bound, _, _ = _bound_in_body(stmt.body)
                _visit_stmts(stmt.body, [*scopes, cls_bound], in_class=True)
                continue
            if isinstance(stmt, ast.AugAssign):
                if isinstance(stmt.target, ast.Name):
                    if stmt.target.id not in _BUILTIN_NAMES and not any(stmt.target.id in sc for sc in scopes):
                        undefined.append((stmt.target.lineno, stmt.target.id))
                else:
                    _visit_expr(stmt.target, scopes)
                _visit_expr(stmt.value, scopes)
                continue
            if isinstance(stmt, ast.AnnAssign):
                if not future_annotations:
                    _visit_expr(stmt.annotation, scopes)
                _visit_expr(stmt.value, scopes)
                if not isinstance(stmt.target, ast.Name):
                    _visit_expr(stmt.target, scopes)
                continue
            if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Pass, ast.Break, ast.Continue)):
                continue
            if isinstance(stmt, ast.Try):
                _visit_stmts(stmt.body, scopes, in_class=in_class)
                for handler in stmt.handlers:
                    _visit_expr(handler.type, scopes)
                    h_scope = {handler.name} if handler.name else set()
                    _visit_stmts(handler.body, [*scopes, h_scope], in_class=in_class)
                _visit_stmts(stmt.orelse, scopes, in_class=in_class)
                _visit_stmts(stmt.finalbody, scopes, in_class=in_class)
                continue
            if isinstance(stmt, ast.If):
                _visit_expr(stmt.test, scopes)
                _visit_stmts(stmt.body, scopes, in_class=in_class)
                _visit_stmts(stmt.orelse, scopes, in_class=in_class)
                continue
            if isinstance(stmt, (ast.For, ast.AsyncFor)):
                _visit_expr(stmt.iter, scopes)
                if not isinstance(stmt.target, ast.Name):
                    _visit_expr(stmt.target, scopes)
                _visit_stmts(stmt.body, scopes, in_class=in_class)
                _visit_stmts(stmt.orelse, scopes, in_class=in_class)
                continue
            if isinstance(stmt, ast.While):
                _visit_expr(stmt.test, scopes)
                _visit_stmts(stmt.body, scopes, in_class=in_class)
                _visit_stmts(stmt.orelse, scopes, in_class=in_class)
                continue
            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    _visit_expr(item.context_expr, scopes)
                    if item.optional_vars is not None and not isinstance(item.optional_vars, ast.Name):
                        _visit_expr(item.optional_vars, scopes)
                _visit_stmts(stmt.body, scopes, in_class=in_class)
                continue
            if isinstance(stmt, ast.Match):
                _visit_expr(stmt.subject, scopes)

                def _visit_pattern_exprs(pat: ast.AST) -> None:
                    if isinstance(pat, ast.MatchClass):
                        _visit_expr(pat.cls, scopes)
                        for p in pat.patterns:
                            _visit_pattern_exprs(p)
                        for p in pat.kwd_patterns:
                            _visit_pattern_exprs(p)
                    elif isinstance(pat, ast.MatchValue):
                        _visit_expr(pat.value, scopes)
                    elif isinstance(pat, ast.MatchAs) and pat.pattern is not None:
                        _visit_pattern_exprs(pat.pattern)
                    elif isinstance(pat, (ast.MatchSequence, ast.MatchOr)):
                        for p in pat.patterns:
                            _visit_pattern_exprs(p)
                    elif isinstance(pat, ast.MatchMapping):
                        for k in pat.keys:
                            _visit_expr(k, scopes)
                        for p in pat.patterns:
                            _visit_pattern_exprs(p)

                for case in stmt.cases:
                    _visit_pattern_exprs(case.pattern)
                    pat_names: set[str] = set()
                    _collect_pattern_names(case.pattern, pat_names)
                    _visit_expr(case.guard, [*scopes, pat_names])
                    _visit_stmts(case.body, [*scopes, pat_names], in_class=in_class)
                continue
            _visit_expr(stmt, scopes)

    _visit_stmts(tree.body, [module_bound], in_class=False)
    return sorted(set(undefined))


def _top_level_src_modules() -> set[str]:
    mods: set[str] = set()
    for entry in SRC_DIR.iterdir():
        if entry.name == "__pycache__" or entry.name.startswith("."):
            continue
        if entry.name == "__init__.py":
            continue
        if entry.is_dir() and (entry / "__init__.py").exists():
            mods.add(entry.name)
        elif entry.is_file() and entry.suffix == ".py":
            mods.add(entry.stem)
    return mods


def _module_files(mod: str) -> list[Path]:
    target = SRC_DIR / mod
    if target.is_dir():
        return sorted(target.rglob("*.py"))
    return [SRC_DIR / f"{mod}.py"]


def _local_imports(py_file: Path, local_mods: set[str]) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    found: set[str] = set()
    rel_parts = py_file.relative_to(SRC_DIR).parts
    # Package depth inside `observatory`: 0 for top-level `observatory/*.py`,
    # 1 for `observatory/subpkg/*.py`, etc.
    pkg_depth = len(rel_parts) - 1

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "observatory" and len(parts) > 1 and parts[1] in local_mods:
                    found.add(parts[1])
                elif parts[0] in local_mods:
                    found.add(parts[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if not node.module:
                    continue
                parts = node.module.split(".")
                if node.module == "observatory":
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top in local_mods:
                            found.add(top)
                elif parts[0] == "observatory" and len(parts) > 1 and parts[1] in local_mods:
                    found.add(parts[1])
                elif parts[0] in local_mods:
                    found.add(parts[0])
            else:
                up = node.level - 1
                if up != pkg_depth:
                    # Relative import stays inside a subpackage (up < pkg_depth) or escapes.
                    continue
                if node.module:
                    top = node.module.split(".")[0]
                    if top in local_mods:
                        found.add(top)
                else:
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top in local_mods:
                            found.add(top)
    return found


class ArchitectureInvariantsTest(unittest.TestCase):
    def test_infra_core_never_imports_domains_or_orchestrators(self) -> None:
        local_mods = _top_level_src_modules()
        forbidden = ORCHESTRATORS | set(MODULE_TO_DOMAIN)
        violations: list[str] = []
        for mod in sorted(INFRA_CORE):
            for py_file in _module_files(mod):
                if not py_file.exists():
                    continue
                for imp in sorted(_local_imports(py_file, local_mods)):
                    if imp in forbidden:
                        rel = py_file.relative_to(ROOT)
                        violations.append(f"{rel} (INFRA_CORE) imports {imp}")
        self.assertEqual(
            violations,
            [],
            "INFRA_CORE must never import domain or orchestrator modules:\n"
            + "\n".join(violations),
        )

    def test_pure_core_has_no_io_or_infra_imports(self) -> None:
        local_mods = _top_level_src_modules()
        forbidden_local = INFRA_CORE | ORCHESTRATORS | set(MODULE_TO_DOMAIN)
        violations: list[str] = []

        for mod in sorted(PURE_CORE):
            for py_file in _module_files(mod):
                if not py_file.exists():
                    continue
                rel = py_file.relative_to(ROOT)
                # Catch both absolute and package-relative local imports (e.g. `from . import db`).
                for imp in sorted(_local_imports(py_file, local_mods)):
                    if imp in forbidden_local:
                        violations.append(
                            f"{rel} (PURE_CORE) imports forbidden local module {imp}"
                        )
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in ast.walk(tree):
                    tops: list[str] = []
                    if isinstance(node, ast.Import):
                        tops = [alias.name.split(".")[0] for alias in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                        tops = [node.module.split(".")[0]]
                    for top in tops:
                        if top in FORBIDDEN_PURE_IO_IMPORTS:
                            violations.append(
                                f"{rel} (PURE_CORE) imports forbidden I/O module {top}"
                            )

        self.assertEqual(
            violations,
            [],
            "PURE_CORE must stay side-effect free:\n" + "\n".join(violations),
        )

    def test_all_modules_classified_and_isolated(self) -> None:
        local_mods = _top_level_src_modules()
        known = SHARED_CORE | ORCHESTRATORS | set(MODULE_TO_DOMAIN)
        self.assertEqual(
            local_mods - known,
            set(),
            f"Unclassified top-level observatory modules: {sorted(local_mods - known)}",
        )
        self.assertEqual(
            known - local_mods,
            set(),
            f"Missing classified observatory modules: {sorted(known - local_mods)}",
        )

        violations: list[str] = []

        for mod in sorted(SHARED_CORE):
            for py_file in _module_files(mod):
                for imp in sorted(_local_imports(py_file, local_mods)):
                    if imp not in SHARED_CORE:
                        rel = py_file.relative_to(ROOT)
                        violations.append(
                            f"{rel} (shared_core) imports non-core module {imp}"
                        )

        for domain, mods in DOMAINS.items():
            for mod in sorted(mods):
                for py_file in _module_files(mod):
                    for imp in sorted(_local_imports(py_file, local_mods)):
                        if imp in SHARED_CORE or imp in mods:
                            continue
                        if (domain, imp) in ALLOWED_CROSS_DOMAIN:
                            continue
                        rel = py_file.relative_to(ROOT)
                        violations.append(
                            f"{rel} (domain={domain}) imports {imp}"
                        )

        self.assertEqual(
            violations,
            [],
            "Architecture dependency violations:\n" + "\n".join(violations),
        )

    def test_no_undefined_names_in_src(self) -> None:
        hits: list[str] = []
        for py_file in sorted(SRC_DIR.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            for lineno, name in _find_undefined_names(py_file):
                rel = py_file.relative_to(ROOT)
                hits.append(f"{rel}:{lineno}: undefined name {name!r}")
        self.assertEqual(
            hits,
            [],
            "Undefined names detected in engine/src/observatory/:\n" + "\n".join(hits),
        )

    def test_schema_version_matches_migrations(self) -> None:
        migration_nums: list[int] = []
        for path in (ENGINE_DIR / "migrations").glob("*.sql"):
            match = re.match(r"^(\d+)-", path.name)
            if match:
                migration_nums.append(int(match.group(1)))
        self.assertTrue(migration_nums, "No NNN-*.sql files found in engine/migrations/")
        self.assertEqual(db.LATEST_SCHEMA_VERSION, max(migration_nums))

    def test_public_repo_boundary(self) -> None:
        if not (ROOT / ".git").exists():
            self.skipTest("not a git checkout")

        proc = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "-z"],
            capture_output=True,
            text=True,
            check=True,
        )
        tracked = [path for path in proc.stdout.split("\x00") if path]

        forbidden_parts = frozenset({
            ".env",
            ".agents",
            "docs",
            ".venv",
            "__pycache__",
            ".DS_Store",
        })
        forbidden_path_res = (
            re.compile(r"^instances/[^/]+/data/"),
            re.compile(r"^instances/[^/]+/workbench/"),
            re.compile(r"^instances/[^/]+/notes/"),
            re.compile(r"^instances/[^/]+/issues/"),
            re.compile(r"^instances/[^/]+/domains/[^/]+/taste\.md$"),
        )
        forbidden_suffixes = (".db", ".sqlite", ".sqlite3", ".bak", ".local.md", ".pyc", ".pyo", ".pyd")

        leaked: list[str] = []
        for path in tracked:
            parts = Path(path).parts
            if any(part in forbidden_parts for part in parts):
                leaked.append(path)
            elif any(rx.search(path) for rx in forbidden_path_res):
                leaked.append(path)
            elif path.endswith(forbidden_suffixes):
                leaked.append(path)

        self.assertEqual(
            leaked,
            [],
            f"Private/local files tracked in public repo: {leaked}",
        )

        secret_pattern = re.compile(
            r"(\bsk-[A-Za-z0-9_-]{16,}|AIza[A-Za-z0-9_-]{35}|AKIA[0-9A-Z]{16}"
            r"|gh[opusr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]+"
            r"|xox[baprs]-[A-Za-z0-9-]+"
            r"|BEGIN (?:RSA |OPENSSH |EC |DSA |ENCRYPTED )?PRIVATE KEY)"
        )
        local_path_pattern = re.compile(r"(/Users/|/home/|/Volumes/)")
        secret_hits: list[str] = []
        path_hits: list[str] = []
        for rel_path in tracked:
            if rel_path.endswith(".DS_Store"):
                continue
            full_path = ROOT / rel_path
            if not full_path.is_file():
                continue
            try:
                raw = full_path.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw[:4096]:
                continue
            text = raw.decode("utf-8", errors="ignore")
            for m in secret_pattern.finditer(text):
                line_no = text[: m.start()].count("\n") + 1
                secret_hits.append(f"{rel_path}:{line_no}: secret-like token")
            if not rel_path.startswith("tests/"):
                for m in local_path_pattern.finditer(text):
                    line_no = text[: m.start()].count("\n") + 1
                    path_hits.append(f"{rel_path}:{line_no}: {m.group(0)}")

        self.assertEqual(
            secret_hits,
            [],
            "Secret-like strings detected in tracked public files:\n"
            + "\n".join(secret_hits),
        )
        self.assertEqual(
            path_hits,
            [],
            "Machine-local absolute paths leaked into tracked public files:\n"
            + "\n".join(path_hits),
        )


if __name__ == "__main__":
    unittest.main()
