"""Optional source-control provenance for reproducible run manifests."""
from __future__ import annotations

import subprocess
from pathlib import Path


def git_commit_sha(repository: Path | None = None) -> str:
    """Return the current commit when available, otherwise an explicit sentinel."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repository,
            capture_output=True, text=True, check=False,
        )
    except OSError:
        return "unavailable"
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def git_worktree_dirty(repository: Path | None = None) -> bool | None:
    """Return dirty state, or None when the source has no usable Git metadata."""
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=repository, capture_output=True, text=True, check=False,
        )
    except OSError:
        return None
    return bool(result.stdout) if result.returncode == 0 else None
