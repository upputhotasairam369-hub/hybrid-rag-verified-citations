import sys
from pathlib import Path

import streamlit as st

# Ensure project root is importable when launched via `streamlit run frontend/streamlit_app.py`.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from frontend.api_client import BackendAPIError, BackendClient
from frontend.components.citations import render_assistant_message
from frontend.components.sidebar import render_sidebar


SUGGESTED_QUESTIONS = [
    "What are the key policies or rules summarized in the selected PDFs?",
    "List any specific numbers, limits, or deadlines mentioned in these documents.",
    "What approval steps or requirements must be followed?",
]


def _apply_custom_css(dark_mode: bool) -> None:
    if dark_mode:
        st.markdown(
            """
            <style>
            .stApp { background-color: #0F172A; color: #F1F5F9; }
            section[data-testid="stSidebar"] { background-color: #1E293B; }
            </style>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <style>
            .stApp { background-color: #F8FAFC; color: #0F172A; }
            div[data-testid="stExpander"] {
                border-radius: 10px;
                background-color: #FFFFFF;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="DocuMind AI — Hybrid RAG Document Assistant",
        page_icon="📄",
        layout="wide",
    )

    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "workspace_id" not in st.session_state:
        st.session_state["workspace_id"] = "default"

    client = BackendClient()
    state = render_sidebar(client)
    _apply_custom_css(state["dark_mode"])

    st.title("DocuMind AI")
    st.caption(
        "Hybrid RAG Document Assistant — Dense + BM25 + RRF + Cross-Encoder "
        "with Local Qwen & Verified PDF Page Citations"
    )

    selected_ids = state["selected_doc_ids"]
    doc_name_map = {
        doc["document_id"]: doc["filename"]
        for doc in state["documents"]
    }
    if selected_ids:
        names = ", ".join(doc_name_map.get(doc_id, doc_id) for doc_id in selected_ids)
        st.info(f"**Active PDF Scope ({len(selected_ids)} selected):** {names}")
    else:
        st.warning(
            "No PDF documents are currently selected. Upload and select at least "
            "one PDF in the left sidebar to start asking questions."
        )

    pending_prompt: str | None = None

    if not st.session_state["messages"]:
        with st.container(border=True):
            st.markdown(
                """
                ### Welcome to DocuMind AI
                Upload any text-based PDF document in the left sidebar to build a local,
                privacy-preserving knowledge base:
                1. **Upload PDFs** — Automatically validated, extracted page by page, chunked, and indexed.
                2. **Hybrid Search + Reranking** — Combines Semantic Dense Vectors + BM25 via Reciprocal Rank Fusion and Cross-Encoder reranking.
                3. **Verified Citations** — Answers include exact PDF filenames, page numbers, supporting quotes, and live page previews.
                """
            )
            st.markdown("**Suggested Questions:**")
            cols = st.columns(len(SUGGESTED_QUESTIONS))
            for idx, suggestion in enumerate(SUGGESTED_QUESTIONS):
                if cols[idx].button(
                    suggestion,
                    key=f"suggest_{idx}",
                    use_container_width=True,
                    disabled=not selected_ids,
                ):
                    pending_prompt = suggestion

    for msg_idx, message in enumerate(st.session_state["messages"]):
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                render_assistant_message(
                    message_idx=msg_idx,
                    response_data=message["data"],
                    client=client,
                    workspace_id=state["workspace_id"],
                    show_debug=state["show_debug"],
                )

    user_input = st.chat_input(
        "Ask a question about your selected PDF documents...",
        disabled=not (state["backend_ok"] and selected_ids),
    )
    prompt = user_input or pending_prompt

    if prompt:
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving PDF evidence, reranking, and verifying citations..."):
                try:
                    response_data = client.ask(
                        question=prompt,
                        document_ids=selected_ids,
                        top_k=state["top_k"],
                        rerank_k=state["rerank_k"],
                        candidate_k=state["candidate_k"],
                        rrf_k=state["rrf_k"],
                        answer_mode=state["answer_mode"],
                        workspace_id=state["workspace_id"],
                    )
                    st.session_state["messages"].append(
                        {"role": "assistant", "data": response_data}
                    )
                    render_assistant_message(
                        message_idx=len(st.session_state["messages"]) - 1,
                        response_data=response_data,
                        client=client,
                        workspace_id=state["workspace_id"],
                        show_debug=state["show_debug"],
                    )
                except BackendAPIError as error:
                    st.error(f"Request failed: {error}")


if __name__ == "__main__":
    main()
