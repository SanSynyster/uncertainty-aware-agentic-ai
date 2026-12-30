"""Loopback HTTP fixtures for the Ollama adapter; no real model or dataset."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Generator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from threading import Thread
from typing import Any

import pytest

from packages.agent_core.local_llm_evaluation import _TimedProvider
from packages.agent_core.providers import LocalProviderError, OllamaProvider, ProviderRequest


class ResponseHandler(BaseHTTPRequestHandler):
    response: dict[str, Any] = {}
    request_body: dict[str, Any] = {}

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers["Content-Length"])
        ResponseHandler.request_body = json.loads(self.rfile.read(length))
        body = json.dumps(self.response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Generator[tuple[ThreadingHTTPServer, str], None, None]:
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), ResponseHandler)
    thread = Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd, f"http://127.0.0.1:{httpd.server_port}/api/chat"
    httpd.shutdown()
    thread.join(timeout=2)


def request() -> ProviderRequest:
    return ProviderRequest("system", "objective", {}, '{"type":"object"}', 64)


def test_ollama_adapter_parses_structured_output_and_usage(server) -> None:
    httpd, endpoint = server
    ResponseHandler.response = {
        "done": True,
        "message": {"role": "assistant", "content": '{"decision":"DEFER"}'},
        "prompt_eval_count": 10,
        "eval_count": 6,
        "total_duration": 123,
    }
    provider = OllamaProvider("qwen3:4b", endpoint=endpoint, num_ctx=4096, num_predict=64)
    response = provider.generate(request())
    assert response.structured == {"decision": "DEFER"}
    assert response.tokens == 16
    assert response.metadata["transport"] == "ollama_loopback"
    assert httpd.server_port > 0


def test_truncated_ollama_response_retains_usage_and_response_identity(server) -> None:
    _, endpoint = server
    ResponseHandler.response = {
        "done": True,
        "done_reason": "length",
        "message": {"role": "assistant", "content": '{"decision":"DEFER"'},
        "prompt_eval_count": 70,
        "eval_count": 29,
    }
    provider = OllamaProvider("qwen3:4b", endpoint=endpoint, num_ctx=4096, num_predict=64)
    with pytest.raises(LocalProviderError) as captured:
        provider.generate(request())
    assert captured.value.stage == "generation_limit"
    assert captured.value.metadata["response_sha256"]
    assert captured.value.metadata["prompt_eval_count"] == "70"
    assert captured.value.metadata["eval_count"] == "29"


def test_request_capture_is_identical_to_provider_call_payload(monkeypatch) -> None:
    from packages.agent_core import providers

    actual_provider_payloads: list[bytes] = []
    captured_payloads: list[bytes] = []

    class MockReply:
        def read(self) -> bytes:
            return json.dumps({
                "model": "qwen3:4b",
                "done": True,
                "done_reason": "stop",
                "message": {"role": "assistant", "content": '{"decision":"ACT"}'},
                "prompt_eval_count": 34,
                "eval_count": 8,
            }).encode()

    def mock_provider_call(request, timeout):
        actual_provider_payloads.append(request.data)
        return MockReply()

    monkeypatch.setattr(providers._LOCAL_HTTP, "open", mock_provider_call)
    provider = OllamaProvider(
        "qwen3:4b",
        endpoint="http://127.0.0.1:11434/api/chat",
        num_ctx=4096,
        num_predict=256,
        temperature=0.0,
        seed=20261112,
        request_capture=captured_payloads.append,
    )
    call = ProviderRequest(
        "criterion text",
        "case question and rendered evidence",
        {"messages": [
            {"role": "system", "content": "criterion text"},
            {"role": "user", "content": "case question and rendered evidence"},
        ]},
        '{"type":"object"}',
        256,
    )

    response = provider.generate(call)

    assert len(actual_provider_payloads) == len(captured_payloads) == 1
    assert captured_payloads[0] == actual_provider_payloads[0]
    assert response.metadata["request_sha256"] == hashlib.sha256(actual_provider_payloads[0]).hexdigest()
    submitted = json.loads(actual_provider_payloads[0])
    assert submitted["messages"] == call.context["messages"]
    assert submitted["format"] == {"type": "object"}
    assert submitted["options"] == {
        "num_ctx": 4096,
        "num_predict": 256,
        "temperature": 0.0,
        "seed": 20261112,
    }


def test_request_capture_failure_prevents_provider_call(monkeypatch) -> None:
    from packages.agent_core import providers

    provider_called = False

    def mock_provider_call(*args, **kwargs):
        nonlocal provider_called
        provider_called = True
        raise AssertionError("provider must not be called after capture failure")

    def failed_capture(payload: bytes) -> None:
        raise OSError("capture path unavailable")

    monkeypatch.setattr(providers._LOCAL_HTTP, "open", mock_provider_call)
    provider = OllamaProvider(
        "qwen3:4b",
        endpoint="http://127.0.0.1:11434/api/chat",
        request_capture=failed_capture,
    )
    with pytest.raises(LocalProviderError, match="capture failed") as raised:
        provider.generate(request())
    assert raised.value.stage == "request_capture"
    assert not provider_called


def test_ollama_adapter_passes_fixed_sampling_seed(server) -> None:
    _, endpoint = server
    ResponseHandler.response = {"done": True, "message": {"role": "assistant", "content": '{"decision":"DEFER"}'}}
    provider = OllamaProvider("qwen3:4b", endpoint=endpoint, seed=731)
    provider.generate(request())
    assert ResponseHandler.request_body["options"]["seed"] == 731
    assert provider.seed == 731


def test_timed_provider_keeps_load_inference_and_total_durations_separate(server) -> None:
    _, endpoint = server
    ResponseHandler.response = {
        "done": True,
        "message": {"role": "assistant", "content": '{"decision":"DEFER"}'},
        "load_duration": 40_000_000,
        "prompt_eval_duration": 20_000_000,
        "eval_duration": 30_000_000,
        "total_duration": 100_000_000,
    }
    timed = _TimedProvider(OllamaProvider("qwen3:4b", endpoint=endpoint))
    response = timed.generate(request())
    assert response.metadata["load_duration_ns"] == "40000000"
    assert timed.load_durations_seconds == [0.04]
    assert timed.inference_durations_seconds == [0.05]
    assert timed.total_durations_seconds == [0.1]


def test_ollama_adapter_validates_tool_calls(server) -> None:
    _, endpoint = server
    ResponseHandler.response = {
        "done": True,
        "message": {
            "role": "assistant",
            "content": "{}",
            "tool_calls": [{"function": {"name": "snapshot_adjacency", "arguments": '{"tx_id":7}'}}],
        },
    }
    response = OllamaProvider("qwen3:4b", endpoint=endpoint).generate(
        ProviderRequest("system", "objective", {"tools": []}, "{}", 64)
    )
    assert response.structured["tool_calls"] == [
        {"name": "snapshot_adjacency", "arguments": {"tx_id": 7}}
    ]


def test_ollama_adapter_accepts_native_tool_call_with_non_json_content(server) -> None:
    _, endpoint = server
    ResponseHandler.response = {
        "done": True,
        "message": {
            "role": "assistant",
            "content": "I will call the tool now.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "function": {"name": "snapshot_adjacency", "arguments": {"tx_id": 7}},
                }
            ],
        },
    }
    response = OllamaProvider("qwen3:4b", endpoint=endpoint).generate(request())
    assert response.structured["tool_calls"] == [
        {"name": "snapshot_adjacency", "arguments": {"tx_id": 7}}
    ]


def test_ollama_adapter_preserves_raw_envelope_on_json_failure(server) -> None:
    _, endpoint = server
    ResponseHandler.response = {
        "done": True,
        "done_reason": "length",
        "message": {"role": "assistant", "content": '{"decision":"DEFER"'},
        "prompt_eval_count": 11,
        "eval_count": 64,
    }
    provider = OllamaProvider("qwen3:4b", endpoint=endpoint, num_ctx=4096, num_predict=64)
    with pytest.raises(LocalProviderError) as raised:
        provider.generate(request())
    assert raised.value.stage == "generation_limit"
    assert '"done_reason": "length"' in raised.value.raw_output
    assert raised.value.metadata["eval_count"] == "64"
    assert raised.value.metadata["prompt_eval_count"] == "11"


def test_ollama_adapter_rejects_generation_limit_even_when_json_is_complete(server):
    _, endpoint = server
    ResponseHandler.response = {
        "done": True,
        "done_reason": "length",
        "message": {"role": "assistant", "content": '{"decision":"DEFER"}'},
    }
    with pytest.raises(LocalProviderError, match="generation limit") as raised:
        OllamaProvider("qwen3:4b", endpoint=endpoint).generate(request())
    assert raised.value.stage == "generation_limit"
    assert raised.value.metadata["done_reason"] == "length"


def test_ollama_adapter_accepts_explicit_endpoint_and_model_names_without_keyword_restrictions() -> None:
    provider = OllamaProvider("qwen3:4b", endpoint="https://ollama.example/api/chat")
    assert provider.endpoint == "https://ollama.example/api/chat"
    with pytest.raises(LocalProviderError, match="credentials"):
        OllamaProvider("qwen3:4b", endpoint="https://user:secret@ollama.example/api/chat")
    assert OllamaProvider("custom-claude-local-model").model == "custom-claude-local-model"


def test_metadata_records_actual_server_version_and_model_details(monkeypatch):
    from urllib.parse import urlparse

    from packages.agent_core import providers

    calls = []

    class Reply:
        def __init__(self, body):
            self.body = BytesIO(json.dumps(body).encode())

        def read(self):
            return self.body.read()

    def open_request(request, timeout):
        calls.append((request.get_method(), urlparse(request.full_url).path, timeout))
        if request.full_url.endswith("/api/version"):
            return Reply({"version": "0.6.2"})
        return Reply({"models": [{"name": "qwen3:4b", "digest": "359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7", "details": {"format": "gguf", "quantization_level": "Q4_K_M"}}]})

    monkeypatch.setattr(providers._LOCAL_HTTP, "open", open_request)
    provider = OllamaProvider("qwen3:4b", endpoint="http://host.docker.internal:11434/api/chat")
    metadata = provider.verify_model_metadata("359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7")
    assert calls == [("GET", "/api/version", 5.0), ("GET", "/api/tags", 5.0)]
    assert metadata["ollama_server_version"] == "0.6.2"


def test_metadata_version_difference_is_allowed_and_configured_digest_is_checked(monkeypatch):
    from packages.agent_core import providers

    class Reply:
        def __init__(self, value):
            self.value = BytesIO(json.dumps(value).encode())

        def read(self):
            return self.value.read()

    monkeypatch.setattr(providers._LOCAL_HTTP, "open", lambda request, timeout: Reply({"version": "0.6.2"}) if request.full_url.endswith("/api/version") else Reply({"models": [{"name": "qwen3:4b", "digest": "actual", "details": {"format": "gguf", "quantization_level": "Q4_K_M"}}]}))
    provider = OllamaProvider("qwen3:4b", endpoint="http://host.docker.internal:11434/api/chat")
    metadata = provider.verify_model_metadata()
    assert metadata["digest"] == "actual"
    assert metadata["ollama_server_version"] == "0.6.2"

    with pytest.raises(LocalProviderError, match="digest"):
        provider.verify_model_metadata("digest")

    def wrong_digest(request, timeout):
        if request.full_url.endswith("/api/version"):
            return Reply({"version": "0.40.11"})
        return Reply({"models": [{"name": "qwen3:4b", "digest": "wrong", "details": {"format": "gguf", "quantization_level": "Q4_K_M"}}]})

    monkeypatch.setattr(providers._LOCAL_HTTP, "open", wrong_digest)
    with pytest.raises(LocalProviderError, match="digest"):
        provider.verify_model_metadata("359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7")


def test_ollama_adapter_reports_transport_failure() -> None:
    captured_payloads: list[bytes] = []
    provider = OllamaProvider(
        "qwen3:4b", endpoint="http://127.0.0.1:1/api/chat", timeout_seconds=0.1,
        request_capture=captured_payloads.append,
    )
    with pytest.raises(LocalProviderError, match="request failed") as raised:
        provider.generate(request())
    assert len(captured_payloads) == 1
    assert hashlib.sha256(captured_payloads[0]).hexdigest() == provider.last_request_sha256
    assert raised.value.metadata["request_sha256"] == provider.last_request_sha256
