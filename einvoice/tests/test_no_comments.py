import ast
import io
import re
import subprocess
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PORT_MODULES = (
    "__init__",
    "audit",
    "cache",
    "capabilities",
    "classifier",
    "coordination",
    "errors",
    "io",
    "items",
    "metrics",
    "reference",
    "spend",
)
ALLOWED_FILES = {f"einvoice/ports/{name}.py" for name in PORT_MODULES}
PRAGMA = re.compile(r"#\s*(noqa|type:|pragma|fmt:|ruff:)")


def _tracked_python():
    out = subprocess.run(
        ["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return [p for p in out.stdout.split() if p not in ALLOWED_FILES]


def _violations(path):
    src = (ROOT / path).read_text(encoding="utf-8")
    found = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type != tokenize.COMMENT:
            continue
        if tok.start[0] == 1 and tok.string.startswith("#!"):
            continue
        if PRAGMA.search(tok.string):
            continue
        found.append(f"{path}:{tok.start[0]} comment")
    found.extend(
        f"{path}:{getattr(node, 'lineno', 1)} docstring"
        for node in ast.walk(ast.parse(src))
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and ast.get_docstring(node, clean=False) is not None
    )
    return found


def test_no_python_file_carries_a_comment_or_docstring():
    found = [v for path in _tracked_python() for v in _violations(path)]
    assert not found, "comments and docstrings belong in AGENTS.md:\n" + "\n".join(found[:20])
