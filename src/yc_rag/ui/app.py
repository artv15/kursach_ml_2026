"""Interactive Streamlit playground for Plain LLM vs RAG and Retriever inspection."""

from __future__ import annotations

import os

import streamlit as st

from yc_rag.ui.client import ApiResult, RAGApiClient

SAMPLE_QUESTIONS = [
    "Какие классы хранения объектов поддерживаются в Yandex Object Storage?",
    "Какие специальные роли предоставляет Yandex Managed Service for PostgreSQL вместо предопределённых и чем особенна роль mdb_write_all_data?",
    "Какие релизные каналы поддерживаются в Yandex Managed Service for Kubernetes, можно ли изменить канал после создания кластера и где нельзя отключить автообновления?",
    "Можно ли назначить NAT-шлюзу в Yandex VPC статический публичный IP-адрес и какой префикс назначения поддерживается в таблице маршрутизации?",
    "Каков срок жизни refresh-токена в Yandex IAM и при каком условии он автоматически перевыпускается?",
    "Распространяется ли SLA на кластер Yandex Managed Service for PostgreSQL из одного хоста и сколько хостов минимум требуется для высокой доступности?",
]


def _render_sources(sources: list[dict]) -> None:
    if not sources:
        st.caption("No retrieved chunks (Plain LLM mode).")
        return
    for idx, src in enumerate(sources, start=1):
        title = f"[{idx}] {src.get('doc_id', '')}  —  score={float(src.get('score', 0.0)):.4f}"
        with st.expander(title, expanded=(idx == 1)):
            section = src.get("section") or ""
            if section:
                st.caption(f"Section: {section}")
            st.text(src.get("text") or "(chunk text omitted)")


def _render_prediction_card(label: str, res: ApiResult) -> None:
    st.subheader(label)
    if not res.ok or not res.data:
        st.error(res.error or "Unknown API error")
        return
    data = res.data
    st.markdown(data.get("answer") or "*Empty answer*")
    st.caption(
        f"model_version: `{data.get('model_version')}` | "
        f"artifact_id: `{data.get('artifact_id')}` | "
        f"retriever: `{data.get('retriever_type')}` | "
        f"llm: `{data.get('llm_model')}` | "
        f"latency: `{res.latency_ms} ms`"
    )
    if data.get("use_rag"):
        st.markdown("**Retrieved Sources**")
        _render_sources(data.get("sources") or [])


def main() -> None:
    """Render the Streamlit RAG & Retriever playground."""
    st.set_page_config(page_title="Yandex Cloud RAG Playground", layout="wide")
    st.title("Yandex Cloud Docs: Plain LLM vs RAG Playground")

    with st.sidebar:
        st.header("Service & Retriever")
        default_url = os.getenv("RAG_API_URL", "http://127.0.0.1:8000")
        api_url = st.text_input("FastAPI Base URL", value=default_url)
        client = RAGApiClient(api_url)

        health = client.health()
        if health.ok and health.data:
            h = health.data
            badge = "Ready" if h.get("ready") else "Index Missing"
            st.success(f"API Status: {h.get('status')} ({badge})")
            st.caption(
                f"**Model version:** `{h.get('model_version')}`  \n"
                f"**Artifact ID:** `{h.get('artifact_id')}`  \n"
                f"**LLM:** `{h.get('llm_model')}`  \n"
                f"**Default retriever:** `{h.get('retriever_type')}`  \n"
                f"**Vector store:** `{h.get('vector_backend', 'faiss')}`"
            )
            if h.get("vector_backend") == "qdrant":
                st.caption("Qdrant Dashboard: http://localhost:6333/dashboard")
            options = h.get("available_retrievers") or ["bm25", "dense", "hybrid"]
            default_ret = h.get("retriever_type")
            default_idx = options.index(default_ret) if default_ret in options else 0
        else:
            st.error(health.error or "API unavailable")
            options = ["bm25", "dense", "hybrid"]
            default_idx = 0

        retriever_type = st.selectbox("Retriever", options=options, index=default_idx)
        top_k = st.slider("Top-K chunks", min_value=1, max_value=20, value=5)

        st.divider()
        st.subheader("Quick Sample Questions")
        selected_sample = st.selectbox(
            "Load example",
            options=["(custom)"] + SAMPLE_QUESTIONS,
            index=0,
        )

    tab_qa, tab_ret = st.tabs(["Plain LLM vs RAG", "Retriever Inspector"])

    with tab_qa:
        default_q = "" if selected_sample == "(custom)" else selected_sample
        question = st.text_area(
            "Question (Russian)",
            value=default_q,
            height=90,
            placeholder="Задайте вопрос по Yandex Cloud (например, про квоты, роли IAM, VPC, S3, Managed PostgreSQL/K8s)...",
        )
        mode = st.radio(
            "Mode",
            options=["Side-by-side (Plain LLM vs RAG)", "RAG only", "Plain LLM only"],
            horizontal=True,
        )
        if st.button("Ask", type="primary", use_container_width=False):
            if mode == "Side-by-side (Plain LLM vs RAG)":
                col_plain, col_rag = st.columns(2)
                with st.spinner("Querying Plain LLM and RAG via FastAPI..."):
                    plain_res = client.predict(question, use_rag=False, top_k=top_k)
                    rag_res = client.predict(
                        question, use_rag=True, top_k=top_k, retriever_type=retriever_type
                    )
                with col_plain:
                    _render_prediction_card("Plain LLM (No Context)", plain_res)
                with col_rag:
                    _render_prediction_card(f"RAG ({retriever_type}, top_k={top_k})", rag_res)
            else:
                use_rag = mode == "RAG only"
                with st.spinner("Calling /predict..."):
                    res = client.predict(
                        question,
                        use_rag=use_rag,
                        top_k=top_k,
                        retriever_type=retriever_type if use_rag else None,
                    )
                _render_prediction_card(mode, res)

    with tab_ret:
        st.caption("Inspect what the retriever selects before passing chunks to the LLM.")
        ret_query = st.text_input(
            "Search query",
            value="" if selected_sample == "(custom)" else selected_sample,
            placeholder="Введите поисковый запрос...",
        )
        if st.button("Search Index"):
            with st.spinner(f"Calling /retrieve ({retriever_type})..."):
                res = client.retrieve(ret_query, top_k=top_k, retriever_type=retriever_type)
            if not res.ok or not res.data:
                st.error(res.error or "Retrieval failed")
            else:
                hits = res.data.get("results") or []
                st.caption(
                    f"Returned {len(hits)} chunks via `{res.data.get('retriever_type')}` "
                    f"in `{res.latency_ms} ms`"
                )
                _render_sources(hits)


if __name__ == "__main__":
    main()
