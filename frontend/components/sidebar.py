from typing import Any

import streamlit as st

from frontend.api_client import BackendAPIError, BackendClient


def render_sidebar(client: BackendClient) -> dict[str, Any]:
    """Render sidebar controls, PDF uploader, document manager, and settings."""
    with st.sidebar:
        st.markdown(
            """
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:4px;">
                <div style="width:34px;height:34px;border-radius:8px;
                            background:linear-gradient(135deg,#0F766E,#0284C7);
                            display:flex;align-items:center;justify-content:center;
                            color:#fff;font-weight:700;font-size:15px;">DM</div>
                <div>
                    <div style="font-size:18px;font-weight:700;line-height:1.1;">DocuMind AI</div>
                    <div style="font-size:12px;opacity:0.72;">Hybrid RAG Document Assistant</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()

        # System connection status
        col_be, col_llm = st.columns(2)
        backend_ok = False
        try:
            workspace_id = st.session_state.get("workspace_id", "default")
            client.get_health(workspace_id=workspace_id)
            backend_ok = True
            col_be.success("API: Online", icon="✅")
        except BackendAPIError:
            col_be.error("API: Offline", icon="❌")

        if backend_ok:
            try:
                ollama_info = client.get_ollama_status()
                if ollama_info.get("reachable") and ollama_info.get("model_available"):
                    col_llm.success(
                        f"LLM: {ollama_info.get('configured_model')}",
                        icon="🤖",
                    )
                elif ollama_info.get("reachable"):
                    col_llm.warning("Model missing", icon="⚠️")
                else:
                    col_llm.warning("Ollama offline", icon="⚠️")
            except BackendAPIError:
                col_llm.warning("Ollama check failed", icon="⚠️")
        else:
            col_llm.info("LLM: Unknown")

        workspace_input = st.text_input(
            "Workspace ID",
            value=st.session_state.get("workspace_id", "default"),
            help="Documents and chats are isolated per workspace ID.",
        ).strip() or "default"
        st.session_state["workspace_id"] = workspace_input

        st.divider()
        st.subheader("Upload PDF Documents")
        uploaded_files = st.file_uploader(
            "Drag and drop PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            key="pdf_uploader",
            help="Uploaded PDFs are automatically validated, chunked per page, and indexed.",
        )

        if uploaded_files and st.button(
            "Process & Index Uploaded PDFs",
            type="primary",
            use_container_width=True,
        ):
            any_uploaded = False
            for uploaded in uploaded_files:
                with st.spinner(f"Indexing {uploaded.name}..."):
                    try:
                        res = client.upload_pdf(
                            filename=uploaded.name,
                            file_bytes=uploaded.getvalue(),
                            workspace_id=workspace_input,
                        )
                        doc = res["document"]
                        any_uploaded = True
                        st.success(
                            f"Indexed **{doc['filename']}** "
                            f"({doc['page_count']} pages, {doc['chunk_count']} chunks)"
                        )
                    except BackendAPIError as error:
                        if error.status_code == 409:
                            st.warning(str(error))
                        elif isinstance(error.payload, dict) and error.payload.get("ocr_required"):
                            st.error(f"OCR Required ({uploaded.name}): {error}")
                        else:
                            st.error(f"Upload failed ({uploaded.name}): {error}")
            if any_uploaded:
                st.rerun()

        st.divider()
        st.subheader("Uploaded Documents")

        documents: list[dict[str, Any]] = []
        if backend_ok:
            try:
                docs_payload = client.list_documents(workspace_id=workspace_input)
                documents = docs_payload.get("documents", [])
            except BackendAPIError as error:
                st.error(f"Unable to fetch documents: {error}")

        indexed_docs = [doc for doc in documents if doc["status"] == "indexed"]
        doc_options = {
            doc["document_id"]: (
                f"{doc['filename']} ({doc['page_count']}p · {doc['chunk_count']} chunks)"
            )
            for doc in indexed_docs
        }

        previous_selected = [
            doc_id
            for doc_id in st.session_state.get("selected_doc_ids", [])
            if doc_id in doc_options
        ]
        if not previous_selected and doc_options:
            previous_selected = list(doc_options.keys())

        selected_doc_ids = st.multiselect(
            "Select PDFs for Question Answering",
            options=list(doc_options.keys()),
            default=previous_selected,
            format_func=lambda doc_id: doc_options[doc_id],
            help="Hybrid retrieval and citations are restricted strictly to these selected PDFs.",
        )
        st.session_state["selected_doc_ids"] = selected_doc_ids

        if not documents:
            st.caption("Knowledge base is empty. Upload a PDF above to begin.")
        else:
            for doc in documents:
                doc_id = doc["document_id"]
                with st.container(border=True):
                    st.markdown(f"**{doc['filename']}**")
                    st.caption(
                        f"Status: `{doc['status']}` · "
                        f"Pages: {doc['page_count']} · "
                        f"Chunks: {doc['chunk_count']}"
                    )
                    col_reidx, col_del = st.columns(2)
                    if col_reidx.button(
                        "Reindex",
                        key=f"reindex_{doc_id}",
                        use_container_width=True,
                    ):
                        with st.spinner(f"Reindexing {doc['filename']}..."):
                            try:
                                client.reindex_document(doc_id, workspace_id=workspace_input)
                                st.success("Reindexed!")
                                st.rerun()
                            except BackendAPIError as error:
                                st.error(str(error))

                    confirm_key = f"confirm_delete_{doc_id}"
                    if not st.session_state.get(confirm_key, False):
                        if col_del.button(
                            "Delete",
                            key=f"del_init_{doc_id}",
                            use_container_width=True,
                        ):
                            st.session_state[confirm_key] = True
                            st.rerun()
                    else:
                        st.warning("Confirm permanent delete?")
                        c1, c2 = st.columns(2)
                        if c1.button(
                            "Confirm",
                            key=f"del_confirm_{doc_id}",
                            type="primary",
                            use_container_width=True,
                        ):
                            try:
                                client.delete_document(doc_id, workspace_id=workspace_input)
                                st.session_state[confirm_key] = False
                                st.rerun()
                            except BackendAPIError as error:
                                st.error(str(error))
                        if c2.button(
                            "Cancel",
                            key=f"del_cancel_{doc_id}",
                            use_container_width=True,
                        ):
                            st.session_state[confirm_key] = False
                            st.rerun()

        st.divider()
        col_new, col_clear = st.columns(2)
        if col_new.button("New Chat", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()
        if col_clear.button("Clear History", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

        with st.expander("Advanced Retrieval & UI Settings"):
            answer_mode = st.radio(
                "Answer Mode",
                options=["verified", "generated"],
                format_func=lambda m: (
                    "Strict Verified Quotes (Extractive)"
                    if m == "verified"
                    else "Generated Answer (Qwen + Source Check)"
                ),
                index=0,
            )
            top_k = st.slider("Final Top K", min_value=1, max_value=5, value=3)
            rerank_k = st.slider(
                "Rerank K",
                min_value=top_k,
                max_value=25,
                value=max(10, top_k),
            )
            candidate_k = st.slider(
                "Candidate K (Dense & BM25)",
                min_value=rerank_k,
                max_value=50,
                value=max(20, rerank_k),
            )
            rrf_k = st.number_input("RRF Constant (k)", min_value=1, max_value=200, value=60)
            show_debug = st.checkbox("Show retrieval scores & latency", value=False)
            dark_mode = st.checkbox("Dark mode", value=False)

    return {
        "backend_ok": backend_ok,
        "workspace_id": workspace_input,
        "documents": documents,
        "selected_doc_ids": selected_doc_ids,
        "answer_mode": answer_mode,
        "top_k": top_k,
        "rerank_k": rerank_k,
        "candidate_k": candidate_k,
        "rrf_k": int(rrf_k),
        "show_debug": show_debug,
        "dark_mode": dark_mode,
    }
