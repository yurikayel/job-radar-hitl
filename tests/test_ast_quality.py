"""AST-based Code Hardening v3.2 quality gate for production and test modules."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src" / "job_radar"
TESTS_DIR = REPO_ROOT / "tests"

MAX_PROD_FUNC_LLOC = 30
MAX_TEST_FUNC_LLOC = 45
MAX_PARAMS = 5
MAX_NESTING = 4
MAX_MODULE_LLOC = 350

NESTING_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.With,
    ast.AsyncWith,
    ast.Match,
)


def _docstring_lines(node: ast.AST) -> set[int]:
    lines: set[int] = set()
    body = getattr(node, "body", None)
    if not body:
        return lines
    first = body[0]
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        lines.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
    return lines


def _count_lloc(node: ast.AST) -> int:
    excluded = _docstring_lines(node)
    stmt_lines: set[int] = set()
    for sub in ast.walk(node):
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            excluded.update(_docstring_lines(sub))
        if isinstance(sub, ast.stmt) and sub.lineno not in excluded:
            stmt_lines.add(sub.lineno)
    return len(stmt_lines) - (1 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else 0)


def _param_count(func: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    args = func.args
    names = [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs]
    if names and names[0] in ("self", "cls"):
        names = names[1:]
    return len(names)


def _max_nesting(node: ast.AST, depth: int = 0) -> int:
    peak = depth
    for child in ast.iter_child_nodes(node):
        is_elif = (
            isinstance(node, ast.If) and isinstance(child, ast.If) and len(node.orelse) == 1 and node.orelse[0] is child
        )
        next_depth = depth if is_elif else (depth + 1 if isinstance(child, NESTING_NODES) else depth)
        peak = max(peak, _max_nesting(child, next_depth))
    return peak


def _check_module(path: Path, max_func_lloc: int) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    rel = path.relative_to(REPO_ROOT).as_posix()
    violations: list[str] = []
    mod_lloc = _count_lloc(tree)
    if mod_lloc > MAX_MODULE_LLOC:
        violations.append(f"{rel}: module LLOC {mod_lloc} > {MAX_MODULE_LLOC}")
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        f_lloc = _count_lloc(node)
        params = _param_count(node)
        nesting = _max_nesting(node)
        if f_lloc > max_func_lloc:
            violations.append(f"{rel}:{node.name}: LLOC {f_lloc} > {max_func_lloc}")
        if params > MAX_PARAMS:
            violations.append(f"{rel}:{node.name}: params {params} > {MAX_PARAMS}")
        if nesting > MAX_NESTING:
            violations.append(f"{rel}:{node.name}: nesting {nesting} > {MAX_NESTING}")
    return violations


def test_production_modules_pass_ast_hardening_gate() -> None:
    """Enforce <=30 LLOC/func, <=5 params, <=4 nesting, <=350 LLOC/module on src/job_radar."""
    violations: list[str] = []
    for py_file in sorted(SRC_DIR.glob("*.py")):
        violations.extend(_check_module(py_file, MAX_PROD_FUNC_LLOC))
    assert violations == [], "AST quality violations:\n" + "\n".join(violations)


def test_test_functions_pass_ast_lloc_gate() -> None:
    """Enforce <=45 LLOC/func, <=5 params, <=4 nesting on tests/*.py."""
    violations: list[str] = []
    for py_file in sorted(TESTS_DIR.glob("*.py")):
        violations.extend(_check_module(py_file, MAX_TEST_FUNC_LLOC))
    assert violations == [], "Test AST quality violations:\n" + "\n".join(violations)
