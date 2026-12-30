"""Provider-neutral structured model interface; no provider SDK is imported."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse, urlunparse
from urllib.request import HTTPRedirectHandler, OpenerDirector, ProxyHandler, Request, build_opener


@dataclass(frozen=True)
class ProviderRequest:
    system: str
    objective: str
    context: Mapping[str, object]
    output_schema: str
    max_tokens: int
    timeout_seconds: float | None = None


@dataclass(frozen=True)
class ProviderResponse:
    model_id: str
    structured: Mapping[str, object]
    finish_reason: str
    tokens: int = 0
    cost: float = 0.0
    metadata: Mapping[str, str] = field(default_factory=dict)
    raw_output: str = ""


class LLMProvider(Protocol):
    def generate(self, request: ProviderRequest) -> ProviderResponse:
        ...


class DeterministicProvider:
    """Test provider returning a fixed structured response without network access."""

    def __init__(self, response: Mapping[str, object], model_id: str = "deterministic-fixture") -> None:
        self.response = dict(response)
        self.model_id = model_id
        self.requests: list[ProviderRequest] = []

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        self.requests.append(request)
        return ProviderResponse(self.model_id, self.response, "stop", raw_output=json.dumps(self.response))


class LocalProviderError(RuntimeError):
    """A local provider could not be validated or returned a valid response.

    ``raw_output`` and ``metadata`` are retained when the provider received a
    response but could not decode it.  This makes failures auditable without
    treating malformed output as a successful decision.
    """

    def __init__(
        self,
        message: str,
        *,
        stage: str = "provider",
        raw_output: str = "",
        metadata: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.raw_output = raw_output
        self.metadata = dict(metadata or {})


class LocalProcessProvider:
    """Invoke a local model executable through stdin/stdout only.

    The adapter rejects URLs and requires an existing local model path. It does
    not claim to be an OS sandbox; callers must run the executable in a network-
    restricted environment before processing protected data.
    """

    def __init__(
        self,
        executable: Path,
        model_path: Path,
        model_id: str,
        timeout_seconds: float = 30.0,
        max_output_bytes: int = 1_000_000,
    ) -> None:
        self.executable = executable.expanduser().resolve()
        self.model_path = model_path.expanduser().resolve()
        self.model_id = model_id
        self.timeout_seconds = timeout_seconds
        self.max_output_bytes = max_output_bytes
        if self.executable.as_uri().startswith(("http:", "https:")):
            raise LocalProviderError("Executable must be a local path")
        if not self.executable.is_file() or not os.access(self.executable, os.X_OK):
            raise LocalProviderError("Local executable is missing or not executable")
        if not self.model_path.is_file():
            raise LocalProviderError("Local model file is missing")
        if timeout_seconds <= 0 or max_output_bytes <= 0:
            raise LocalProviderError("Provider limits must be positive")

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        payload = json.dumps(
            {
                "system": request.system,
                "objective": request.objective,
                "context": dict(request.context),
                "output_schema": request.output_schema,
                "max_tokens": request.max_tokens,
            },
            separators=(",", ":"),
        )
        try:
            completed = subprocess.run(
                [str(self.executable), "--model", str(self.model_path)],
                input=payload,
                text=True,
                capture_output=True,
                check=False,
                timeout=(min(self.timeout_seconds, request.timeout_seconds)
                    if request.timeout_seconds is not None else self.timeout_seconds),
                env={"PATH": os.environ.get("PATH", "")},
            )
        except subprocess.TimeoutExpired as exc:
            raise LocalProviderError("Local provider timed out") from exc
        if completed.returncode != 0:
            raise LocalProviderError(f"Local provider failed with exit code {completed.returncode}")
        raw = completed.stdout.encode()
        if len(raw) > self.max_output_bytes:
            raise LocalProviderError("Local provider output exceeded the configured limit")
        try:
            parsed = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise LocalProviderError("Local provider returned invalid JSON") from exc
        if not isinstance(parsed, dict) or not isinstance(parsed.get("structured"), dict):
            raise LocalProviderError("Local provider response lacks structured output")
        structured = parsed["structured"]
        if "tool_call" in structured:
            tool_call = structured["tool_call"]
            if (
                not isinstance(tool_call, dict)
                or not isinstance(tool_call.get("name"), str)
                or not isinstance(tool_call.get("arguments"), dict)
            ):
                raise LocalProviderError("Local provider returned an invalid tool call")
        return ProviderResponse(
            self.model_id,
            structured,
            str(parsed.get("finish_reason", "stop")),
            int(parsed.get("tokens", 0)),
            float(parsed.get("cost", 0.0)),
            {"transport": "local_subprocess", "network": "not_sandboxed"},
            completed.stdout,
        )


class _RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise LocalProviderError(f"Ollama redirect rejected: {newurl}")


_LOCAL_HTTP: OpenerDirector = build_opener(ProxyHandler({}), _RejectRedirects())


class OllamaProvider:
    """Ollama chat adapter for an explicitly configured HTTP endpoint."""

    def __init__(
        self,
        model: str,
        endpoint: str = "http://127.0.0.1:11434/api/chat",
        num_ctx: int = 4096,
        num_predict: int = 256,
        temperature: float = 0.0,
        timeout_seconds: float = 60.0,
        keep_alive: str | int = "0",
        seed: int | None = None,
        allowed_models: frozenset[str] | None = None,
        expected_digest: str | None = None,
        model_format: str | None = None,
        quantization: str | None = None,
        request_capture: Callable[[bytes], None] | None = None,
    ) -> None:
        parsed = urlparse(endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise LocalProviderError("Ollama endpoint must be an HTTP(S) URL without embedded credentials")
        if parsed.path != "/api/chat" or parsed.query or parsed.fragment:
            raise LocalProviderError("Unexpected Ollama endpoint path")
        self._validate_model_name(model, allowed_models)
        if num_ctx < 1024 or num_predict < 1 or timeout_seconds <= 0 or temperature < 0:
            raise LocalProviderError("Invalid Ollama generation limits")
        self.model = model
        self.endpoint = endpoint
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.keep_alive = keep_alive
        if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool) or seed < 0):
            raise LocalProviderError("Sampling seed must be a non-negative integer")
        self.seed = seed
        self.allowed_models = allowed_models
        self.expected_digest = expected_digest
        self.model_format = model_format
        self.quantization = quantization
        self.request_capture = request_capture
        self.last_request_sha256: str | None = None

    @staticmethod
    def _validate_model_name(model: str, allowed_models: frozenset[str] | None = None) -> None:
        """Validate an Ollama model identity and any caller-configured exact allowlist."""
        normalized = model.strip().lower()
        if not normalized:
            raise LocalProviderError("Ollama model identity is required")
        if allowed_models is not None and normalized not in {item.strip().lower() for item in allowed_models}:
            raise LocalProviderError("Ollama model identity is not in the configured allowlist")

    def verify_model_metadata(self, expected_digest: str | None = None) -> Mapping[str, object]:
        """Read actual server and model metadata, checking only configured identities."""
        parsed = urlparse(self.endpoint)
        version_url = urlunparse((parsed.scheme, parsed.netloc, "/api/version", "", "", ""))
        tags_url = urlunparse((parsed.scheme, parsed.netloc, "/api/tags", "", "", ""))
        try:
            version_response = _LOCAL_HTTP.open(Request(version_url, method="GET"), timeout=min(5.0, self.timeout_seconds))
            version_payload = json.loads(version_response.read())
            server_version = version_payload.get("version") if isinstance(version_payload, dict) else None
            if not isinstance(server_version, str) or not server_version.strip():
                raise LocalProviderError("Ollama version metadata is missing a version string")
            response = _LOCAL_HTTP.open(Request(tags_url, method="GET"), timeout=min(5.0, self.timeout_seconds))
            payload = json.loads(response.read())
        except LocalProviderError:
            raise
        except (HTTPError, URLError, TimeoutError, OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
            raise LocalProviderError(f"Unable to verify local Ollama model metadata: {exc}") from exc
        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list) or not models:
            raise LocalProviderError("Ollama model metadata has no models list")
        named = [item for item in models if isinstance(item, dict) and item.get("name") == self.model]
        if len(named) != 1:
            raise LocalProviderError("Ollama model metadata has a missing or duplicate model identity")
        match = named[0]
        if not isinstance(match, dict):
            raise LocalProviderError("Expected Ollama model identity is not installed locally")
        if any(key in match for key in ("remote", "cloud", "provider", "source")):
            raise LocalProviderError("Ollama model metadata contains remote-model fields")
        if not isinstance(match, dict):
            raise LocalProviderError("Expected Ollama model identity is not installed locally")
        digest = match.get("digest")
        if not isinstance(digest, str) or not digest:
            raise LocalProviderError("Installed Ollama model metadata has no digest")
        if expected_digest is not None and digest != expected_digest:
            raise LocalProviderError("Installed Ollama model digest does not match the configured digest")
        details_value = match.get("details")
        details: dict[str, object] = details_value if isinstance(details_value, dict) else {}
        if self.model_format is not None and details.get("format") != self.model_format.lower():
            raise LocalProviderError("Installed Ollama model format differs from the configured format")
        if self.quantization is not None and details.get("quantization_level") != self.quantization:
            raise LocalProviderError("Installed Ollama model quantization differs from the configured value")
        return {**match, "ollama_server_version": server_version}

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        self.last_request_sha256 = None
        messages = request.context.get("messages")
        if not isinstance(messages, list):
            messages = [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.objective},
            ]
        options: dict[str, object] = {
            "num_ctx": self.num_ctx,
            "num_predict": min(request.max_tokens, self.num_predict),
            "temperature": self.temperature,
        }
        body: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": options,
            "keep_alive": self.keep_alive,
        }
        if self.seed is not None:
            options["seed"] = self.seed
        tools = request.context.get("tools")
        if tools is not None:
            if not isinstance(tools, list):
                raise LocalProviderError("Ollama tools must be a list")
            body["tools"] = tools
            if request.context.get("native_tools") is not True:
                body["format"] = self._schema(request.output_schema)
        else:
            body["format"] = self._schema(request.output_schema)
        payload = json.dumps(body, separators=(",", ":")).encode("utf-8")
        request_sha256 = hashlib.sha256(payload).hexdigest()
        self.last_request_sha256 = request_sha256
        if self.request_capture is not None:
            try:
                self.request_capture(payload)
            except Exception as exc:  # noqa: BLE001 - fail closed before sending uncaptured input
                raise LocalProviderError("Exact request capture failed before provider transmission", stage="request_capture") from exc
        try:
            response = _LOCAL_HTTP.open(
                Request(self.endpoint, data=payload, headers={"Content-Type": "application/json"}),
                timeout=(min(self.timeout_seconds, request.timeout_seconds)
                         if request.timeout_seconds is not None else self.timeout_seconds),
            )
            raw = response.read()
        except (HTTPError, URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            raise LocalProviderError(
                f"Local Ollama request failed: {exc}",
                stage="request",
                metadata={"request_sha256": request_sha256},
            ) from exc
        response_sha256 = hashlib.sha256(raw).hexdigest()
        response_identity = {"transport": "ollama_loopback", "endpoint": self.endpoint,
                             "request_sha256": request_sha256, "response_sha256": response_sha256}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LocalProviderError(
                "Ollama returned invalid JSON",
                stage="response_extraction",
                raw_output=raw.decode(errors="replace"),
                metadata=response_identity,
            ) from exc
        if not isinstance(parsed, dict) or not isinstance(parsed.get("message"), dict):
            raise LocalProviderError("Ollama response lacks a message", stage="response_extraction",
                                     raw_output=raw.decode(errors="replace"), metadata=response_identity)
        returned_model = parsed.get("model")
        if returned_model is not None and returned_model != self.model:
            raise LocalProviderError("Ollama response model identity does not match the configured model",
                                     stage="model_identity", raw_output=raw.decode(errors="replace"),
                                     metadata=response_identity)
        response_metadata = {
            "transport": "ollama_loopback",
            "endpoint": self.endpoint,
            "done": str(parsed.get("done", "")),
            "done_reason": str(parsed.get("done_reason", "")),
            "total_duration_ns": str(parsed.get("total_duration", "")),
            "load_duration_ns": str(parsed.get("load_duration", "")),
            "prompt_eval_duration_ns": str(parsed.get("prompt_eval_duration", "")),
            "eval_duration_ns": str(parsed.get("eval_duration", "")),
            "prompt_eval_count": str(parsed.get("prompt_eval_count", "")),
            "eval_count": str(parsed.get("eval_count", "")),
            "request_sha256": request_sha256,
            "response_sha256": response_sha256,
        }
        if not parsed.get("done", True) or parsed.get("done_reason") in {"length", "max_tokens"}:
            raise LocalProviderError(
                "Ollama stopped at a generation limit",
                stage="generation_limit",
                raw_output=raw.decode(errors="replace"),
                metadata=response_metadata,
            )
        message = parsed["message"]
        tool_calls = message.get("tool_calls")
        if tool_calls is not None and not isinstance(tool_calls, list):
            raise LocalProviderError("Ollama tool calls are not a list", stage="response_extraction",
                                     raw_output=raw.decode(errors="replace"), metadata=response_metadata)
        content = message.get("content", "")
        structured: dict[str, object]
        if isinstance(tool_calls, list) and tool_calls:
            # Native tool responses may include prose or an empty content field;
            # the function call is the structured action and is validated below.
            structured = {}
        elif isinstance(content, str):
            try:
                value = json.loads(content)
            except json.JSONDecodeError as exc:
                raise LocalProviderError(
                    "Ollama content is not valid structured JSON",
                    stage="json_decoding",
                    raw_output=raw.decode(errors="replace"),
                    metadata=response_metadata,
                ) from exc
            if not isinstance(value, dict):
                raise LocalProviderError("Ollama structured output must be an object", stage="response_extraction",
                                         raw_output=raw.decode(errors="replace"), metadata=response_metadata)
            structured = value
        else:
            raise LocalProviderError("Ollama message content is not text", stage="response_extraction",
                                     raw_output=raw.decode(errors="replace"), metadata=response_metadata)
        if tool_calls is not None:
            try:
                structured["tool_calls"] = self._validate_tool_calls(tool_calls)
            except ValueError as exc:
                raise LocalProviderError("Ollama tool calls failed validation", stage="response_validation",
                                         raw_output=raw.decode(errors="replace"), metadata=response_metadata) from exc
        return ProviderResponse(
            self.model,
            structured,
            "length" if not parsed.get("done", True) or parsed.get("done_reason") == "length" else "stop",
            int(parsed.get("prompt_eval_count", 0)) + int(parsed.get("eval_count", 0)),
            0.0,
            {
                "transport": "ollama_loopback",
                "endpoint": self.endpoint,
                "model_id": self.model,
                "model_digest": self.expected_digest or "",
                "total_duration_ns": str(parsed.get("total_duration", "")),
                "load_duration_ns": str(parsed.get("load_duration", "")),
                "prompt_eval_duration_ns": str(parsed.get("prompt_eval_duration", "")),
                "eval_duration_ns": str(parsed.get("eval_duration", "")),
                "done_reason": str(parsed.get("done_reason", "")),
                "prompt_eval_count": str(parsed.get("prompt_eval_count", "")),
                "eval_count": str(parsed.get("eval_count", "")),
                "request_sha256": request_sha256,
                "response_sha256": response_sha256,
            },
            raw.decode(errors="replace"),
        )

    @staticmethod
    def _schema(output_schema: str) -> object:
        try:
            schema = json.loads(output_schema)
        except json.JSONDecodeError:
            return "json"
        return schema if isinstance(schema, dict) else "json"

    @staticmethod
    def _validate_tool_calls(tool_calls: list[object]) -> list[dict[str, object]]:
        validated: list[dict[str, object]] = []
        for call in tool_calls:
            if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
                raise LocalProviderError("Malformed Ollama tool call")
            function = call["function"]
            name = function.get("name")
            arguments = function.get("arguments", {})
            if not isinstance(name, str):
                raise LocalProviderError("Ollama tool call lacks a function name")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError as exc:
                    raise LocalProviderError("Ollama tool arguments are invalid JSON") from exc
            if not isinstance(arguments, dict):
                raise LocalProviderError("Ollama tool arguments must be an object")
            validated.append({"name": name, "arguments": arguments})
        return validated
