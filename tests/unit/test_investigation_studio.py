from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from apps.studio.config import (
    DEFAULT_CORPUS,
    StudioConfig,
    cleanup_uploaded_corpus,
    diagnostic_snapshot,
    execute_investigation,
    execute_uncertainty_diagnostic,
    get_investigator,
    is_local_endpoint,
    store_uploaded_corpus,
    validate_config,
    validate_corpus_bytes,
)
from apps.studio.presentation import (
    actual_follow_up_behaviour,
    diagnostic_requirements,
    evidence_rows,
    result_export,
    status_label,
    trace_rows,
)
from packages.agent_core.providers import LocalProviderError, ProviderRequest, ProviderResponse
from packages.agent_core.structured_requirements import (
    SIMPLIFIED_COVERAGE_SCHEMA,
    SIMPLIFIED_DECOMPOSITION_SCHEMA,
)

APP_PATH = Path(__file__).resolve().parents[2] / "apps" / "investigation_studio.py"


def _app_test(provider: Any, timeout: int = 15) -> Any:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(APP_PATH), default_timeout=timeout)
    app.session_state["_studio_provider_override"] = provider
    return app


class StudioProvider:
    model = "fixture-qwen"
    temperature = 0
    seed = 17
    num_ctx = 8192
    num_predict = 384
    timeout_seconds = 30

    def __init__(self, *, fail_on: int | None = None) -> None:
        self.calls: list[ProviderRequest] = []
        self.fail_on = fail_on

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        self.calls.append(request)
        if self.fail_on == len(self.calls):
            raise LocalProviderError("Fixture provider is unavailable", stage="request")
        metadata = {"prompt_eval_count": "44", "eval_count": "6", "total_duration_ns": "900000000"}
        if request.output_schema == SIMPLIFIED_DECOMPOSITION_SCHEMA:
            response: dict[str, object] = {"requirements": [{
                "requirement_id": "r1", "information_need": "The founder of Ardent Observatory",
            }]}
        elif request.output_schema == SIMPLIFIED_COVERAGE_SCHEMA:
            response = {"assessments": [{"requirement_id": "r1", "status": "supported",
                "evidence_aliases": ["E1"]}]}
        else:
            response = {"answer": "Mira Sol", "citations": ["E1"]}
        return ProviderResponse(self.model, response, "stop", metadata=metadata,
                                raw_output=json.dumps(response))


def _config(path: Path = DEFAULT_CORPUS, *, strategy: str = "entity_conditioned",
            **changes: Any) -> StudioConfig:
    from packages.agent_core import load_corpus

    _, digest = load_corpus(path)
    value: dict[str, Any] = {
        "corpus_sha256": digest, "corpus_path": str(path), "model": "fixture-qwen",
        "endpoint": "http://127.0.0.1:11434/api/chat", "strategy": strategy,
        "initial_passages": 8, "additional_passages": 3, "context_records": 24,
        "continuation_passages": 3,
        "context_bytes": 12_000, "output_tokens": 384, "max_calls": 5,
        "max_operations": 8, "max_tokens": 12_000, "max_seconds": 180.0,
    }
    value.update(changes)
    if value["strategy"] == "initial_only":
        value["additional_passages"] = 0
    return StudioConfig(**value)


def test_corpus_upload_contract_and_session_cleanup(tmp_path: Path) -> None:
    payload = DEFAULT_CORPUS.read_bytes()
    rows, digest = validate_corpus_bytes(payload)
    assert rows and digest
    session: dict[str, Any] = {}
    path, uploaded_digest = store_uploaded_corpus(session, payload)
    assert path.is_file()
    assert uploaded_digest == digest
    assert session["_studio_upload_record_count"] == len(rows)
    cleanup_uploaded_corpus(session)
    assert not path.exists()
    assert "_studio_upload_path" not in session
    with pytest.raises(ValueError, match="UTF-8 JSON array or JSONL"):
        validate_corpus_bytes(b"not json")
    with pytest.raises(ValueError, match="contains no records"):
        validate_corpus_bytes(b"[]")


def test_upload_replacement_and_cleanup_invalidate_old_corpus_and_investigator() -> None:
    session: dict[str, Any] = {"_studio_investigator": object(), "_studio_investigator_key": ("old",)}
    first = b'[{"id":"a","text":"Alpha"}]'
    second = b'[{"id":"b","text":"Bravo"}]'
    old_path, _ = store_uploaded_corpus(session, first)
    new_path, _ = store_uploaded_corpus(session, second)
    assert not old_path.exists()
    assert new_path.exists()
    cleanup_uploaded_corpus(session)
    assert not new_path.exists()
    assert "_studio_investigator" not in session


def test_clearing_streamlit_uploader_removes_session_temporary_corpus(tmp_path: Path) -> None:
    folder = tmp_path / "uploaded-session"
    folder.mkdir()
    path = folder / "uploaded-corpus.json"
    path.write_text('[{"id":"a","text":"Alpha"}]', encoding="utf-8")
    app = _app_test(StudioProvider())
    app.session_state["studio_corpus_source"] = "Upload JSON corpus"
    app.session_state["_studio_upload_dir"] = str(folder)
    app.session_state["_studio_upload_path"] = str(path)
    app.session_state["_studio_upload_digest"] = "synthetic"
    app.session_state["_studio_investigator"] = object()
    app.session_state["_studio_investigator_key"] = ("synthetic",)
    app.run()
    assert not path.exists()
    assert "_studio_investigator" not in app.session_state


def test_uploaded_canonical_identity_is_validated_before_investigation() -> None:
    payload = b'[{"id":"p1","text":"Evidence","canonical_passage_id":"p_other"}]'
    with pytest.raises(ValueError, match="does not match evidence reference"):
        validate_corpus_bytes(payload)


def test_supported_application_configuration_is_explicitly_validated() -> None:
    validate_config(_config())
    with pytest.raises(ValueError, match="zero additional passages"):
        validate_config(StudioConfig(**{**_config(strategy="initial_only").__dict__,
                                        "additional_passages": 1}))
    with pytest.raises(ValueError, match="Reader model name"):
        validate_config(_config(model=" "))
    assert is_local_endpoint("http://localhost:11434/api/chat")
    assert not is_local_endpoint("https://inference.example/api")


def test_application_discloses_non_local_inference_endpoint() -> None:
    app = _app_test(StudioProvider())
    app.run()
    app.text_input(key="studio_endpoint").set_value("https://inference.example/api").run()
    assert any("sent to this configured non-local inference endpoint" in item.value
               for item in app.warning)


def test_session_reuses_investigator_only_for_compatible_configuration() -> None:
    session: dict[str, Any] = {}
    provider = StudioProvider()
    config = _config()
    first = get_investigator(session, config, provider)
    assert get_investigator(session, config, provider) is first
    changed = get_investigator(session, _config(model="fixture-qwen-next"), provider)
    assert changed is not first
    separate_session: dict[str, Any] = {}
    assert get_investigator(separate_session, config, provider) is not first


@pytest.mark.parametrize("strategy", ["initial_only", "ordinary_continuation", "entity_conditioned"])
def test_real_investigator_path_returns_serializable_operational_result(strategy: str) -> None:
    provider = StudioProvider()
    session: dict[str, Any] = {}
    config = _config(strategy=strategy)
    result = execute_investigation(session, config, "Who founded Ardent Observatory?",
                                   provider_override=provider)
    assert result["strategy"] == strategy
    assert result["decision"] == "ACT"
    assert result["answer"] == "Mira Sol"
    assert status_label(result) == "Operationally accepted"
    assert result["evidence"]
    assert result["trace"]
    assert result["resource_usage"]["provider_invocations"] == 1
    assert len(provider.calls) == 1
    assert json.loads(result_export(result, config.to_dict()))["result"]["question"] == \
        "Who founded Ardent Observatory?"


def test_provider_failure_result_is_visible_without_replacing_exception_with_success() -> None:
    provider = StudioProvider(fail_on=1)
    result = execute_investigation({}, _config(), "Who founded Ardent Observatory?",
                                   provider_override=provider)
    assert result["decision"] == "DEFER"
    assert status_label(result) == "Provider failure"
    assert result["resource_usage"]["provider_invocations"] == 1


def test_evidence_and_trace_adapters_preserve_visibility_and_event_order() -> None:
    result = {
        "strategy": "entity_conditioned", "resource_usage": {"provider_invocations": 1},
        "evidence": [
            {"evidence_id": "runtime-one", "canonical_passage_id": "p_one", "source_title": "A",
             "citation_alias": "E1", "content": "visible text", "acquired_in_round": 1,
             "retained_in_final_context": True, "reader_visible_in_calls": [1]},
            {"evidence_id": "runtime-two", "canonical_passage_id": "p_two", "source_title": "B",
             "content": "omitted text", "acquired_in_round": 2, "retained_in_final_context": False,
             "reader_visible_in_calls": []},
        ],
        "claims": [], "trace": [{"event": "retrieval", "iteration": 9}, {"event": "reader", "iteration": 1}],
    }
    rows = evidence_rows(result)
    assert rows[0]["_visibility_status"] == "Visible to reader"
    assert rows[1]["_visibility_status"] == "Not visible to reader"
    assert [row["event"] for row in trace_rows(result)] == ["retrieval", "reader"]
    assert "acquired but excluded" in actual_follow_up_behaviour(result)
    no_reader = {**result, "resource_usage": {"provider_invocations": 0}}
    assert evidence_rows(no_reader)[0]["_visibility_status"] == "Reader not invoked"


def test_json_export_redacts_endpoint_credentials_and_private_path() -> None:
    result = {"runtime_metadata": {"endpoint": "https://user:secret@localhost:8443/api?key=hidden"},
              "question": "test"}
    exported = result_export(result, {"corpus_path": "/private/data/corpus.json",
                                     "endpoint": "https://user:secret@localhost:8443/api?key=hidden"})
    assert "secret" not in exported and "hidden" not in exported
    assert "/private/data" not in exported
    assert "https://localhost:8443/api" in exported


@pytest.mark.parametrize(("result", "expected"), [
    ({"decision": "ACT", "answer": "x"}, "Operationally accepted"),
    ({"decision": "DEFER", "answer": None, "reason_code": "reader_token_budget_exhausted"}, "Budget exhausted"),
    ({"decision": "DEFER", "answer": None, "reason_code": "candidate_unavailable"}, "Answer unavailable"),
    ({"decision": "DEFER", "answer": None, "adaptive_details": {"reader_candidate": {
        "execution_status": "provider_failure"}}}, "Provider failure"),
])
def test_operational_result_labels(result: dict[str, Any], expected: str) -> None:
    assert status_label(result) == expected


def test_budget_exhaustion_trace_overrides_generic_unavailable_label() -> None:
    result = {"decision": "DEFER", "answer": None, "reason_code": "candidate_unavailable",
        "trace": [{"event": "budget_check", "outcome_code": "time_budget_exhausted"}]}
    assert status_label(result) == "Budget exhausted"


def test_uncertainty_lab_is_separate_and_uses_existing_diagnostic_schema() -> None:
    provider = StudioProvider()
    session: dict[str, Any] = {}
    result = execute_uncertainty_diagnostic(session, _config(),
        "Who founded Ardent Observatory?", provider_override=provider)
    details = result["adaptive_details"]
    assert result["strategy"] == "adaptive_requirement_guided"
    assert details["coverage_available"] is True
    rows = diagnostic_requirements(result)
    assert rows[0]["coverage_assessment"]["status"] == "supported"
    assert len(provider.calls) == 3


def test_app_test_preset_and_navigation_do_not_run_provider() -> None:
    provider = StudioProvider()
    app = _app_test(provider, timeout=15)
    app.run()
    assert not app.exception
    assert provider.calls == []
    app.selectbox(key="demo_preset").select("Direct answer").run()
    assert app.session_state["studio_question"] == "Who founded Ardent Observatory?"
    assert app.session_state["studio_strategy"] == "initial_only"
    assert provider.calls == []
    app.radio(key="studio_page").set_value("Evidence").run()
    assert provider.calls == []
    assert any("Run an investigation" in item.value for item in app.info)


def test_app_test_explicit_investigation_uses_real_shared_investigator() -> None:
    provider = StudioProvider()
    app = _app_test(provider, timeout=20)
    app.run()
    assert provider.calls == []
    app.text_area(key="_studio_question_widget").set_value("Who founded Ardent Observatory?")
    app.button(key="run-investigation").click().run()
    saved = app.session_state["last_investigation"]
    assert saved["result"]["decision"] == "ACT"
    assert saved["result"]["answer"] == "Mira Sol"
    assert len(provider.calls) == 1
    assert any("Operationally accepted" in item.value for item in app.success)
    assert any("Citation references" in item.value for item in app.markdown)
    assert app.session_state["_studio_investigator"].corpus_sha256 == saved["configuration"]["corpus_sha256"]
    assert app.get("download_button")


def test_app_test_comparison_runs_only_on_button_and_keeps_partial_results() -> None:
    provider = StudioProvider(fail_on=2)
    app = _app_test(provider, timeout=20)
    app.run()
    app.radio(key="studio_page").set_value("Compare").run()
    app.text_area(key="_comparison_question_widget").set_value("Who founded Ardent Observatory?")
    assert provider.calls == []
    app.button(key="run-comparison").click().run()
    history = app.session_state["comparison_history"]
    assert len(history[-1]["results"]) == 2
    assert isinstance(history[-1]["results"][0].get("result"), dict)
    assert history[-1]["results"][1]["result"]["decision"] == "DEFER"
    assert history[-1]["results"][1]["result"]["reason_code"] == "provider_transport_failure"
    assert len(provider.calls) == 2


def test_entry_point_imports_from_streamlit_directory_without_pytest_pythonpath() -> None:
    root = APP_PATH.parents[1]
    code = (
        "import runpy,sys; root=" + repr(str(root)) + "; "
        "sys.path=[p for p in sys.path if p not in ('', root)]; "
        "runpy.run_path(" + repr(str(APP_PATH)) + ", run_name='studio_launch_import_check')"
    )
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                               cwd=APP_PATH.parent, timeout=20, check=False)
    assert completed.returncode == 0, completed.stderr


def test_comparison_continuation_budget_is_independent_of_initial_only_sidebar() -> None:
    provider = StudioProvider()
    app = _app_test(provider, timeout=20)
    app.run()
    app.slider(key="studio_additional_passages").set_value(3).run()
    app.selectbox(key="studio_strategy").select("initial_only").run()
    app.radio(key="studio_page").set_value("Compare").run()
    app.text_area(key="_comparison_question_widget").set_value("Who founded Ardent Observatory?").run()
    assert app.session_state["studio_strategy"] == "initial_only"
    assert app.session_state["studio_additional_passages"] == 3
    app.multiselect(key="comparison_strategies").set_value([
        "initial_only", "ordinary_continuation", "entity_conditioned"]).run()
    app.button(key="run-comparison").click().run()
    rows = app.session_state["comparison_history"][-1]["results"]
    assert [row["configuration"]["additional_passages"] for row in rows] == [0, 3, 3]
    assert [row["configuration"]["initial_passages"] for row in rows] == [8, 8, 8]
    assert all(len(row["result"]["evidence"]) <= allowance
               for row, allowance in zip(rows, (8, 11, 11), strict=True))
    assert all(row["status"] == "completed" for row in rows)
    assert len(provider.calls) == 3


def test_app_test_uncertainty_lab_is_not_automatic() -> None:
    provider = StudioProvider()
    app = _app_test(provider, timeout=20)
    app.run()
    app.radio(key="studio_page").set_value("Uncertainty Lab").run()
    assert provider.calls == []
    assert "diagnostic_result" not in app.session_state
    app.text_area(key="_diagnostic_question_widget").set_value("Who founded Ardent Observatory?").run()
    app.button(key="run-diagnostic").click().run()
    assert len(provider.calls) == 3
    assert app.session_state["diagnostic_result"]["result"]["adaptive_details"]["coverage_available"]
    assert app.session_state["diagnostic_result"]["result"]["adaptive_details"]["requirement_decomposition_available"]


def test_diagnostic_insufficient_budget_is_explicit_and_does_not_call_provider() -> None:
    provider = StudioProvider()
    app = _app_test(provider)
    app.run()
    app.radio(key="studio_page").set_value("Uncertainty Lab").run()
    app.text_area(key="_diagnostic_question_widget").set_value("Who founded Ardent Observatory?").run()
    app.slider(key="diagnostic_max_calls").set_value(2).run()
    app.button(key="run-diagnostic").click().run()
    assert provider.calls == []
    assert app.session_state["diagnostic_error"]["status"] == "failed"
    assert "at least 3 model calls" in app.session_state["diagnostic_error"]["error"]


def test_questions_prefill_once_and_survive_navigation_without_overwriting_edits() -> None:
    app = _app_test(StudioProvider())
    app.run()
    app.text_area(key="_studio_question_widget").set_value("Question from Investigate").run()
    app.radio(key="studio_page").set_value("Compare").run()
    assert app.text_area(key="_comparison_question_widget").value == "Question from Investigate"
    app.text_area(key="_comparison_question_widget").set_value("Edited comparison question").run()
    app.radio(key="studio_page").set_value("Investigate").run()
    app.radio(key="studio_page").set_value("Compare").run()
    assert app.text_area(key="_comparison_question_widget").value == "Edited comparison question"
    app.radio(key="studio_page").set_value("Uncertainty Lab").run()
    assert app.text_area(key="_diagnostic_question_widget").value == "Question from Investigate"


def test_latest_diagnostic_failure_persists_and_previous_success_is_marked() -> None:
    provider = StudioProvider(fail_on=4)
    app = _app_test(provider, timeout=20)
    app.run()
    app.radio(key="studio_page").set_value("Uncertainty Lab").run()
    app.text_area(key="_diagnostic_question_widget").set_value("Who founded Ardent Observatory?").run()
    app.button(key="run-diagnostic").click().run()
    assert app.session_state["diagnostic_result"]["status"] == "completed"
    app.text_area(key="_diagnostic_question_widget").set_value("").run()
    app.button(key="run-diagnostic").click().run()
    assert app.session_state["diagnostic_error"]["status"] == "failed"
    app.radio(key="studio_page").set_value("Investigate").run()
    app.radio(key="studio_page").set_value("Uncertainty Lab").run()
    assert any("Latest diagnostic attempt failed" in item.value for item in app.error)
    assert any("previous successful diagnostic is preserved" in item.value for item in app.warning)


def test_strategy_execution_passes_effective_passage_allowance_to_investigator(monkeypatch: Any) -> None:
    import apps.studio.config as config_module

    calls: list[dict[str, Any]] = []

    class RecordingInvestigator:
        def investigate(self, question: str, **kwargs: Any) -> Any:
            calls.append(kwargs)
            n = kwargs["initial_passages"] + kwargs["additional_passages"]
            return type("Result", (), {"to_dict": lambda self: {"question": question,
                "strategy": kwargs["strategy"], "evidence": [{"id": i} for i in range(n)]}})()

    monkeypatch.setattr(config_module, "get_investigator", lambda *_args, **_kwargs: RecordingInvestigator())
    config = _config(strategy="initial_only", additional_passages=0, continuation_passages=3)
    outputs = [execute_investigation({}, config, "Question", strategy=strategy)
               for strategy in ("initial_only", "ordinary_continuation", "entity_conditioned")]
    assert [(call["initial_passages"], call["additional_passages"]) for call in calls] == [
        (8, 0), (8, 3), (8, 3)]
    assert [len(output["evidence"]) for output in outputs] == [8, 11, 11]


def test_evidence_and_trace_allow_selection_of_saved_comparison_runs() -> None:
    provider = StudioProvider()
    app = _app_test(provider, timeout=20)
    app.run()
    app.text_area(key="_studio_question_widget").set_value("Who founded Ardent Observatory?").run()
    app.button(key="run-investigation").click().run()
    app.radio(key="studio_page").set_value("Compare").run()
    app.text_area(key="_comparison_question_widget").set_value("Who founded Ardent Observatory?").run()
    app.multiselect(key="comparison_strategies").set_value(["ordinary_continuation", "entity_conditioned"]).run()
    app.button(key="run-comparison").click().run()
    app.radio(key="studio_page").set_value("Evidence").run()
    options = app.selectbox(key="inspect-run-evidence").options
    assert len(options) == 3
    assert any("Compare" in str(value) and "ordinary_continuation" in str(value) for value in options)
    app.selectbox(key="inspect-run-evidence").select(options[1]).run()
    assert app.session_state["selected_run_id"] is not None
    app.radio(key="studio_page").set_value("Trace").run()
    assert app.session_state["selected_run_id"] is not None


def test_provider_failure_displays_underlying_error_and_action() -> None:
    provider = StudioProvider(fail_on=1)
    app = _app_test(provider, timeout=20)
    app.run()
    app.text_area(key="_studio_question_widget").set_value("Who founded Ardent Observatory?").run()
    app.button(key="run-investigation").click().run()
    assert any("Fixture provider is unavailable" in item.value for item in app.error)


def test_diagnostic_export_snapshot_uses_effective_context_and_budget() -> None:
    snapshot = diagnostic_snapshot(_config(context_records=3, context_bytes=1500,
        strategy="initial_only", additional_passages=0, continuation_passages=3),
        "Diagnostic question", max_calls=5, max_operations=12, max_tokens=24000, max_seconds=600)
    exported = json.loads(result_export({"question": "Diagnostic question", "adaptive_details": {}}, snapshot))
    config = exported["configuration"]
    assert config["context_records"] == 24
    assert config["context_bytes"] == 12000
    assert config["diagnostic_type"] == "adaptive_requirement_guided"
    assert config["resource_budget"]["model_calls"] == 5
    assert "strategy" not in config
    assert config["question"] == "Diagnostic question"


def test_previous_result_notice_tracks_changed_question() -> None:
    app = _app_test(StudioProvider())
    app.session_state["last_investigation"] = {"run_id": "r1", "status": "completed",
        "result": {"decision": "DEFER", "answer": None, "reason_code": "candidate_unavailable",
            "evidence": [], "resource_usage": {"provider_invocations": 0}},
        "configuration": _config().to_dict(), "question": "Old question"}
    app.run()
    assert any("previous completed result" in item.value for item in app.info)


@pytest.mark.parametrize(("result", "element", "label"), [
    ({"decision": "DEFER", "answer": None, "reason_code": "candidate_unavailable",
      "evidence": [], "resource_usage": {"provider_invocations": 0}}, "info", "Answer unavailable"),
    ({"decision": "DEFER", "answer": None, "reason_code": "invalid_or_invisible_citations",
      "evidence": [], "resource_usage": {"provider_invocations": 1}, "adaptive_details": {
          "reader_candidate": {"answer": "candidate", "validation_status": "invalid_or_invisible_citations"}}},
     "error", "Candidate rejected"),
    ({"decision": "DEFER", "answer": None, "reason_code": "reader_token_budget_exhausted",
      "evidence": [], "resource_usage": {"provider_invocations": 0}}, "warning", "Budget exhausted"),
    ({"decision": "DEFER", "answer": None, "reason_code": "provider_transport_failure",
      "evidence": [], "resource_usage": {"provider_invocations": 1}, "adaptive_details": {
          "reader_candidate": {"execution_status": "provider_failure"}}}, "warning", "Provider failure"),
])
def test_app_test_renders_operational_failure_states(result: dict[str, Any], element: str,
                                                     label: str) -> None:
    app = _app_test(StudioProvider())
    app.session_state["last_investigation"] = {"result": result, "configuration": {}, "question": "q"}
    app.run()
    rendered = getattr(app, element)
    assert any(label in str(item.value) for item in rendered)
