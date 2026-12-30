from pathlib import Path

from packages.agent_core.provenance import git_commit_sha, git_worktree_dirty


def test_git_metadata_is_optional_for_source_archives(tmp_path: Path) -> None:
    assert git_commit_sha(tmp_path) == "unavailable"
    assert git_worktree_dirty(tmp_path) is None
