from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping
from pathlib import Path

CORPUS_DIR_ENV = "EINVOICE_CORPUS_DIR"
CORPUS_DIR_IN_CHECKOUT = Path("data") / "corpus"


class CorpusDirError(RuntimeError):
    pass


def main_checkout(start: Path) -> Path | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],  # noqa: S607 - git from PATH, as the operator runs it
            cwd=start,
            capture_output=True,
            text=True,
            check=False,
        )
    except (FileNotFoundError, NotADirectoryError):
        return None
    if result.returncode != 0:
        return None
    return Path(result.stdout.strip()).parent


def corpus_dir(environ: Mapping[str, str] = os.environ, start: Path | None = None) -> Path:
    configured = environ.get(CORPUS_DIR_ENV, "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    origin = start if start is not None else Path(__file__).resolve().parent
    root = main_checkout(origin)
    if root is None:
        raise CorpusDirError(
            f"{CORPUS_DIR_ENV} is not set and {origin} is not inside a git checkout, "
            "so there is no main checkout to find the corpus directory in"
        )
    return root / CORPUS_DIR_IN_CHECKOUT


def existing_corpus_dir(environ: Mapping[str, str] = os.environ, start: Path | None = None) -> Path:
    path = corpus_dir(environ, start)
    if not path.is_dir():
        raise CorpusDirError(
            f"the corpus directory {path} does not exist; set {CORPUS_DIR_ENV} to where it is"
        )
    return path
