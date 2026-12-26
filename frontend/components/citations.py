from typing import Any

import streamlit as st

from frontend.api_client import BackendAPIError, BackendClient


def render_status_badge(response_data: dict[str, Any]) -> None:
    """Display an accurate verification status distinguishing source vs claim checks."""
    status = response_data.get("status", "")
    if status == "quotes_verified":
        st.success(
            "Verified PDF Evidence (Exact quotes validated against original PDF pages)",
            icon="✅",
        )
    elif status == "generated_with_verified_sources":
        st.info(
            "Generated Answer — Cited PDF sources verified "
            "(generated prose claims are not semantically audited)",
            icon="ℹ️",
        )
    elif status == "insufficient_evidence":
        st.warning(
            "Insufficient Evidence — No supported answer found in the selected PDFs",
            icon="⚠️",
        )
    elif status == "verification_failed":
        reason = response_data.get("reason", "Citation check failed.")
        st.error(
            f"Citation Verification Failed — {reason}",
            icon="🚫",
        )


def render_assistant_message(
    *,
    message_idx: int,
    response_data: dict[str, Any],
    client: BackendClient,
    workspace_id: str,
    show_debug: bool,
) -> None:
    """Render an assistant response with verified PDF page citations and previews."""
    render_status_badge(response_data)

    answer_text = response_data.get("answer") or (
        response_data.get("reason")
        or "Unable to return an answer because citation verification failed."
    )
    st.markdown(answer_text)

    with st.expander("Copy answer text"):
        st.code(answer_text, language=None)

    citations = response_data.get("citations") or []
    if citations:
        st.markdown("**Citations & Supporting Evidence**")
        for cit_idx, citation in enumerate(citations):
            source_id = citation["source_id"]
            filename = citation["source"]
            page_num = citation["page_number"]
            doc_id = citation["document_id"]
            verified_label = "Verified PDF Page" if citation.get("verified") else "Unverified"

            header = (
                f"[{source_id}] {filename} — Page {page_num} ({verified_label})"
            )
            with st.expander(header, expanded=(cit_idx == 0)):
                st.markdown(f"> {citation['quote']}")
                st.caption(
                    f"Document ID: `{doc_id}` · Page: **{page_num}** · "
                    f"Chunk ID: `{citation['chunk_id'][:16]}...`"
                )

                if show_debug:
                    scores = []
                    if citation.get("dense_score") is not None:
                        scores.append(f"Dense similarity: `{citation['dense_score']}`")
                    if citation.get("bm25_score") is not None:
                        scores.append(f"BM25 score: `{citation['bm25_score']}`")
                    if citation.get("rrf_score") is not None:
                        scores.append(f"RRF score: `{citation['rrf_score']}`")
                    if citation.get("rerank_score") is not None:
                        scores.append(f"Cross-Encoder score: `{citation['rerank_score']}`")
                    if scores:
                        st.caption("Retrieval Debug Scores (not confidence %): " + " · ".join(scores))

                col_preview, col_open, col_dl = st.columns(3)
                preview_key = f"show_preview_{message_idx}_{cit_idx}"
                if col_preview.button(
                    f"Preview Page {page_num}",
                    key=f"btn_prev_{message_idx}_{cit_idx}",
                    use_container_width=True,
                ):
                    st.session_state[preview_key] = not st.session_state.get(
                        preview_key,
                        False,
                    )

                public_url = client.build_public_page_url(
                    document_id=doc_id,
                    page_number=page_num,
                    workspace_id=workspace_id,
                )
                col_open.link_button(
                    f"Open PDF Page {page_num}",
                    url=public_url,
                    use_container_width=True,
                )

                dl_key = f"pdf_bytes_{doc_id}"
                if dl_key not in st.session_state:
                    if col_dl.button(
                        "Prepare PDF Download",
                        key=f"btn_dl_{message_idx}_{cit_idx}",
                        use_container_width=True,
                    ):
                        try:
                            st.session_state[dl_key] = client.get_document_file(
                                document_id=doc_id,
                                workspace_id=workspace_id,
                            )
                            st.rerun()
                        except BackendAPIError as error:
                            st.error(f"Could not fetch PDF: {error}")
                else:
                    col_dl.download_button(
                        label=f"Download {filename}",
                        data=st.session_state[dl_key],
                        file_name=filename,
                        mime="application/pdf",
                        key=f"dl_ready_{message_idx}_{cit_idx}",
                        use_container_width=True,
                    )

                if st.session_state.get(preview_key, False):
                    try:
                        png_bytes = client.get_document_page_preview(
                            document_id=doc_id,
                            page_number=page_num,
                            workspace_id=workspace_id,
                        )
                        st.image(
                            png_bytes,
                            caption=f"{filename} — Page {page_num}",
                            use_container_width=True,
                        )
                    except BackendAPIError as error:
                        st.error(f"Unable to render page preview: {error}")

    if show_debug and response_data.get("total_latency_ms") is not None:
        st.caption(
            f"Telemetry — Model: `{response_data.get('model')}` · "
            f"Retrieved chunks: `{response_data.get('retrieved_chunks', 0)}` · "
            f"Retrieval: `{response_data.get('retrieval_latency_ms')} ms` · "
            f"Generation: `{response_data.get('generation_latency_ms')} ms` · "
            f"Total: `{response_data.get('total_latency_ms')} ms`"
        )
