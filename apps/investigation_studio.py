"""Optional Streamlit application for the shared evidence Investigator."""

from __future__ import annotations

# Streamlit launches the entry-point directory as the first import location.
# Keep the documented `streamlit run apps/...` command self-contained by also
# exposing the repository root for the existing `apps.studio` package.
import sys
from pathlib import Path

import streamlit as st

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from apps.studio.config import (  # noqa: E402
    DEFAULT_CORPUS,
    STRATEGIES,
    StudioConfig,
    cleanup_uploaded_corpus,
    is_local_endpoint,
    store_uploaded_corpus,
)
from apps.studio.state import clear_results, initialize_session  # noqa: E402
from apps.studio.views import (  # noqa: E402
    render_compare,
    render_evidence,
    render_investigate,
    render_trace,
    render_uncertainty,
)
from packages.agent_core import load_corpus  # noqa: E402


def _sidebar_config() -> tuple[StudioConfig | None, str | None]:
    st.sidebar.markdown("### Investigation setup")
    source = st.sidebar.selectbox("Corpus", ["Public fictional corpus", "Upload JSON corpus"],
                                 key="studio_corpus_source")
    corpus_path = DEFAULT_CORPUS
    corpus_digest = ""
    error: str | None = None
    if source == "Public fictional corpus":
        cleanup_uploaded_corpus(st.session_state)
        try:
            _, corpus_digest = load_corpus(DEFAULT_CORPUS)
        except (OSError, ValueError) as exc:
            error = f"The included fictional corpus could not be loaded: {exc}"
    else:
        uploaded = st.sidebar.file_uploader("JSON or JSONL corpus", type=["json", "jsonl"], key="studio-upload")
        if uploaded is None:
            cleanup_uploaded_corpus(st.session_state)
            error = "Upload a JSON array or JSONL corpus to continue. The upload remains local to this session."
        else:
            try:
                corpus_path, corpus_digest = store_uploaded_corpus(st.session_state, uploaded.getvalue())
                record_count = st.session_state.get("_studio_upload_record_count", 0)
                st.sidebar.caption(f"Validated {record_count:,} corpus records.")
            except (OSError, ValueError) as exc:
                error = f"Uploaded corpus is invalid: {exc}"

    st.sidebar.text_input("Reader model", key="studio_model",
                          help="The model must already be available through the selected local provider.")
    st.sidebar.text_input("Ollama endpoint", key="studio_endpoint")
    if not is_local_endpoint(str(st.session_state["studio_endpoint"])):
        st.sidebar.warning("Questions and reader-visible evidence are sent to this configured non-local inference endpoint.")
    st.sidebar.selectbox("Retrieval strategy", STRATEGIES, key="studio_strategy",
        help="Entity-conditioned is preselected here only; the Python API keeps its historical default.")
    initial = st.sidebar.slider("Initial passage limit", 1, 64, key="studio_initial_passages")
    selected_strategy = str(st.session_state["studio_strategy"])
    additional = st.sidebar.slider("Additional passage limit", 0, 3,
        key="studio_additional_passages",
        disabled=selected_strategy == "initial_only",
        help="Initial-only requests no follow-up retrieval.")
    context_records = st.sidebar.slider("Context record limit", 1, 64, key="studio_context_records")
    context_bytes = st.sidebar.number_input("Context byte limit", min_value=1, max_value=100_000,
        step=512, key="studio_context_bytes")
    output_tokens = st.sidebar.slider("Generation limit", 1, 384, key="studio_output_tokens")
    max_calls = st.sidebar.slider("Reader-call budget", 1, 8, key="studio_max_calls",
        help="The three fixed strategies make at most one reader call.")
    max_operations = st.sidebar.slider("Shared operation budget", 0, 64, key="studio_max_operations")
    max_tokens = st.sidebar.number_input("Total token budget", min_value=0, max_value=100_000,
        step=500, key="studio_max_tokens")
    max_seconds = st.sidebar.number_input("Time budget (seconds)", min_value=0.0, max_value=3600.0,
        step=10.0, key="studio_max_seconds")
    if error:
        st.sidebar.error(error)
        return None, error
    configured_additional = int(additional)
    config = StudioConfig(corpus_sha256=corpus_digest, corpus_path=str(corpus_path),
        model=str(st.session_state["studio_model"]), endpoint=str(st.session_state["studio_endpoint"]),
        strategy=selected_strategy, initial_passages=int(initial),
        additional_passages=0 if selected_strategy == "initial_only" else configured_additional,
        continuation_passages=configured_additional,
        context_records=int(context_records), context_bytes=int(context_bytes), output_tokens=int(output_tokens),
        max_calls=int(max_calls), max_operations=int(max_operations), max_tokens=int(max_tokens),
        max_seconds=float(max_seconds))
    return config, None


def main() -> None:
    st.set_page_config(page_title="Investigation Studio", page_icon="◎", layout="wide",
                       initial_sidebar_state="expanded")
    initialize_session(st.session_state)
    st.sidebar.title("Investigation Studio")
    st.sidebar.caption("Uncertainty-Aware Agentic AI")
    page = st.sidebar.radio("Workspace", ["Investigate", "Evidence", "Trace", "Compare", "Uncertainty Lab"],
                            key="studio_page")
    config, config_error = _sidebar_config()
    st.sidebar.divider()
    st.sidebar.button("Clear saved results", on_click=clear_results, args=(st.session_state,), width="stretch")
    st.sidebar.caption("Local demonstration · explicit execution only · no model downloads")
    st.title("Investigation Studio")
    st.caption("Uncertainty-Aware Agentic AI · evidence acquisition, operational validation and trace inspection")
    if page == "Investigate":
        if config is not None:
            render_investigate(config)
        else:
            st.warning(config_error or "Choose a valid corpus and configuration.")
    elif page == "Evidence":
        render_evidence(config)
    elif page == "Trace":
        render_trace(config)
    elif page == "Compare":
        if config is not None:
            render_compare(config)
        else:
            st.warning(config_error or "Choose a valid corpus and configuration.")
    elif page == "Uncertainty Lab":
        if config is not None:
            render_uncertainty(config)
        else:
            st.warning(config_error or "Choose a valid corpus and configuration.")
    with st.sidebar.expander("Research context", expanded=False):
        st.write("On 400 fresh HotpotQA bridge questions, entity-conditioned continuation improved lexical F1 by "
                 "about .048 (grouped 95% interval [.026, .072]) at about 3.1% additional elapsed time. "
                 "The result used pooled supplied contexts, matched passage and reader budgets, and one reader configuration.")
        st.caption("Historical benchmark result, not a live-demo score. No adaptive stopping policy is validated; human semantic assessment remains pending.")


if __name__ == "__main__":
    main()
