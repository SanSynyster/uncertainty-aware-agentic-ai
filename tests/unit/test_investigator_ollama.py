from __future__ import annotations

import http.client
import json
from pathlib import Path
from urllib.error import URLError

import pytest

from packages.agent_core.investigator import Investigator
from packages.agent_core.providers import OllamaProvider

CORPUS = Path(__file__).parents[2] / "examples" / "investigation_corpus.json"


class Response:
    def __init__(self, value: dict[str, object] | None = None, read_error: Exception | None = None) -> None:
        self.payload = json.dumps(value or {}).encode()
        self.read_error = read_error

    def read(self) -> bytes:
        if self.read_error is not None:
            raise self.read_error
        return self.payload


class ControlledTransport:
    def __init__(self, *, chat: dict[str, object] | None = None, fail_chat: bool = False,
                 metadata_failure: bool = False, missing_model: bool = False,
                 chat_sequence: list[dict[str, object] | Exception] | None = None) -> None:
        self.chat = chat
        self.fail_chat = fail_chat
        self.metadata_failure = metadata_failure
        self.missing_model = missing_model
        self.chat_sequence = list(chat_sequence or [])
        self.paths: list[str] = []
        self.timeouts: list[float] = []

    def open(self, request, timeout: float = 0) -> Response:
        path = request.full_url.rsplit("/", 1)[-1]
        self.paths.append(path)
        self.timeouts.append(timeout)
        if path == "chat":
            if self.chat_sequence:
                item = self.chat_sequence.pop(0)
                if isinstance(item, Exception):
                    raise item
                return Response(item)
            if self.fail_chat:
                raise URLError("controlled inference transport failure")
            assert self.chat is not None
            return Response(self.chat)
        if self.metadata_failure:
            raise URLError("controlled metadata transport failure")
        if path == "version":
            return Response({"version": "test-ollama-1.2"})
        if path == "tags":
            models = [] if self.missing_model else [{"name": "qwen3:4b", "digest": "sha256:test-digest", "details": {}}]
            return Response({"models": models})
        raise AssertionError(f"Unexpected URL {request.full_url}")


def provider() -> OllamaProvider:
    return OllamaProvider("qwen3:4b", timeout_seconds=3)


def successful_chat() -> dict[str, object]:
    report = {
        "decision": "ACT",
        "claims": [{"text": "Valve V-7 was replaced on 12 March 2031.", "evidence_aliases": ["E1"]}],
        "explanation": "Maintenance ticket records replacement.",
        "requested_evidence": [],
        "escalation_reason": "",
        "uncertainty": "low",
    }
    return {
        "model": "qwen3:4b",
        "message": {"content": json.dumps(report)},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 80,
        "eval_count": 34,
        "total_duration": 100_000_000,
    }


def test_ollama_success_survives_failed_post_run_metadata_lookup(monkeypatch) -> None:
    transport = ControlledTransport(chat=successful_chat(), metadata_failure=True)
    monkeypatch.setattr("packages.agent_core.providers._LOCAL_HTTP", transport)
    result = Investigator(CORPUS, provider=provider()).investigate("When was valve V-7 replaced?", strategy="fixed")
    assert result.decision == "ACT"
    assert result.answer == "Valve V-7 was replaced on 12 March 2031."
    assert result.runtime_metadata["metadata_status"] == "unavailable"
    assert "metadata transport failure" in result.runtime_metadata["metadata_error"]
    assert result.resource_usage["provider_invocations"] == 1
    assert result.resource_usage["tokens"] == 114
    assert 0 < transport.timeouts[0] <= 3
    assert any(event.event == "model_call" and event.provider_invoked for event in result.trace.events)


def test_unavailable_ollama_endpoint_returns_structured_execution_failure(monkeypatch) -> None:
    transport = ControlledTransport(fail_chat=True, metadata_failure=True)
    monkeypatch.setattr("packages.agent_core.providers._LOCAL_HTTP", transport)
    result = Investigator(CORPUS, provider=provider()).investigate("When was valve V-7 replaced?", strategy="fixed")
    assert result.decision == "DEFER"
    assert result.reason_code == "reasoning_failure"
    assert result.runtime_metadata["metadata_status"] == "unavailable"
    assert result.resource_usage["provider_invocations"] == 1
    assert result.resource_usage["failed_provider_invocations"] == 1
    assert result.resource_usage["tokens"] is None
    assert result.resource_usage["reported_token_usage_incomplete"] is True
    assert any(event.event == "model_call" and event.success is False for event in result.trace.events)
    json.loads(json.dumps(result.to_dict()))


def test_missing_model_and_failed_inference_metadata_are_both_reported(monkeypatch) -> None:
    transport = ControlledTransport(fail_chat=True, missing_model=True)
    monkeypatch.setattr("packages.agent_core.providers._LOCAL_HTTP", transport)
    result = Investigator(CORPUS, provider=provider()).investigate("When was valve V-7 replaced?", strategy="fixed")
    assert result.decision == "DEFER"
    assert result.reason_code == "reasoning_failure"
    assert result.runtime_metadata["metadata_status"] == "unavailable"
    assert "no models list" in result.runtime_metadata["metadata_error"]
    assert result.trace.events


def test_successful_inference_with_full_metadata_records_observed_values(monkeypatch) -> None:
    transport = ControlledTransport(chat=successful_chat())
    monkeypatch.setattr("packages.agent_core.providers._LOCAL_HTTP", transport)
    result = Investigator(CORPUS, provider=provider()).investigate("When was valve V-7 replaced?", strategy="fixed")
    assert result.runtime_metadata["metadata_status"] == "available"
    assert result.runtime_metadata["model_digest"] == "sha256:test-digest"
    assert result.runtime_metadata["ollama_server_version"] == "test-ollama-1.2"


@pytest.mark.parametrize("failure", [ConnectionResetError("server disconnected"), http.client.IncompleteRead(b"partial")])
def test_transport_disconnect_returns_structured_json_result(monkeypatch, capsys, failure: Exception) -> None:
    from packages.agent_core import cli

    transport = ControlledTransport(chat_sequence=[failure], metadata_failure=True)
    monkeypatch.setattr("packages.agent_core.providers._LOCAL_HTTP", transport)
    real_investigator = Investigator

    class ConfiguredInvestigator:
        def __new__(cls, *args, **kwargs):
            return real_investigator(*args, provider=provider(), **kwargs)

    monkeypatch.setattr(cli, "Investigator", ConfiguredInvestigator)
    code = cli.main(["investigate", "When was valve V-7 replaced?", "--strategy", "fixed", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["decision"] == "DEFER"
    assert payload["resource_usage"]["provider_invocations"] == 1
    assert payload["resource_usage"]["failed_provider_invocations"] == 1


def test_connection_failure_after_successful_reasoning_preserves_prior_trace_and_evidence(monkeypatch) -> None:
    acquire = {
        "decision": "ACQUIRE_INFORMATION", "claims": [],
        "explanation": "Need another source.", "requested_evidence": ["valve V-7 maintenance ticket date"],
        "escalation_reason": "", "uncertainty": {"evidence": "high"},
    }
    transport = ControlledTransport(chat_sequence=[successful_chat(), ConnectionResetError("mid-request disconnect")],
                                    metadata_failure=True)
    monkeypatch.setattr("packages.agent_core.providers._LOCAL_HTTP", transport)
    # The first answer is valid; use a purpose-built acquisition proposal for the first round.
    transport.chat_sequence[0] = {
        "model": "qwen3:4b", "message": {"content": json.dumps(acquire)}, "done": True,
        "done_reason": "stop", "prompt_eval_count": 55, "eval_count": 18,
    }
    result = Investigator(CORPUS, provider=provider()).investigate(
        "Find the maintenance evidence for valve V-7", strategy="iterative", max_follow_up_retrievals=2,
    )
    assert result.decision == "DEFER"
    assert result.resource_usage["provider_invocations"] == 2
    assert result.resource_usage["successful_provider_responses"] == 1
    assert result.resource_usage["failed_provider_invocations"] == 1
    assert result.resource_usage["known_token_subtotal"] == 73
    assert result.resource_usage["reported_token_usage_incomplete"] is True
    model_events = [event for event in result.trace.events if event.event == "model_call"]
    assert len(model_events) == 2
    assert model_events[0].provider_response_received is True
    assert model_events[1].provider_response_received is False
    assert result.evidence
    assert any(event.event == "tool_call" for event in result.trace.events)
