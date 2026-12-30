"""Fixture-only local provider tests; no model or dataset is used."""

from __future__ import annotations

from pathlib import Path

import pytest

from packages.agent_core.providers import (
    LocalProcessProvider,
    LocalProviderError,
    ProviderRequest,
)


def make_executable(tmp_path: Path, body: str) -> Path:
    script = tmp_path / "fixture_provider.py"
    script.write_text("#!/usr/bin/env python3\n" + body)
    script.chmod(0o755)
    return script


def test_local_provider_parses_structured_output_and_accounts_usage(tmp_path: Path) -> None:
    executable = make_executable(
        tmp_path,
        "import json, sys; json.load(sys.stdin); print(json.dumps({'structured': {'decision': 'DEFER'}, 'tokens': 7, 'finish_reason': 'stop'}))",
    )
    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"fixture model")
    provider = LocalProcessProvider(executable, model, "fixture-model")
    response = provider.generate(ProviderRequest("system", "objective", {}, "Decision", 20))
    assert response.structured == {"decision": "DEFER"}
    assert response.tokens == 7
    assert response.metadata["transport"] == "local_subprocess"


def test_local_provider_rejects_invalid_json(tmp_path: Path) -> None:
    executable = make_executable(tmp_path, "import sys; sys.stdin.read(); print('not-json')")
    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"fixture model")
    provider = LocalProcessProvider(executable, model, "fixture-model")
    with pytest.raises(LocalProviderError, match="invalid JSON"):
        provider.generate(ProviderRequest("system", "objective", {}, "Decision", 20))


def test_local_provider_requires_local_files(tmp_path: Path) -> None:
    with pytest.raises(LocalProviderError, match="executable"):
        LocalProcessProvider(tmp_path / "missing", tmp_path / "missing.gguf", "missing")


def test_local_provider_rejects_invalid_tool_call(tmp_path: Path) -> None:
    executable = make_executable(
        tmp_path,
        "import json, sys; sys.stdin.read(); print(json.dumps({'structured': {'tool_call': {'name': 3}}}))",
    )
    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"fixture model")
    provider = LocalProcessProvider(executable, model, "fixture-model")
    with pytest.raises(LocalProviderError, match="invalid tool call"):
        provider.generate(ProviderRequest("system", "objective", {}, "Decision", 20))


def test_local_provider_timeout_is_bounded(tmp_path: Path) -> None:
    executable = make_executable(tmp_path, "import time, sys; sys.stdin.read(); time.sleep(0.1)")
    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"fixture model")
    provider = LocalProcessProvider(executable, model, "fixture-model", timeout_seconds=0.01)
    with pytest.raises(LocalProviderError, match="timed out"):
        provider.generate(ProviderRequest("system", "objective", {}, "Decision", 20))
