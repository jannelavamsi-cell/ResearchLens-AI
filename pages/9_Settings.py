"""
ResearchLens AI - Settings & System Configuration Page.
Powered by ResearchMind runtime configuration (`.env` + `data/settings.json`),
with live Gemini API connectivity verification and retrieval controls.
"""

import streamlit as st

from researchmind.config import DEFAULT_CHAT_MODELS, DEFAULT_EMBED_MODELS, get_settings
from researchmind.gemini import get_llm_client
from ui.components import banner, page_header, render_footer, safe_page_render
from ui.theme import inject_custom_css

inject_custom_css()


@safe_page_render
def render_settings() -> None:
    settings = get_settings()

    page_header(
        title="Settings & System Diagnostics",
        subtitle="Manage LLM runtime configuration, verify API connectivity, and inspect retrieval parameters.",
        icon="⚙️",
        badge="System Hub",
    )

    tab_provider, tab_retrieval, tab_about = st.tabs([
        "🤖 LLM & Intelligence Provider",
        "🔍 Retrieval & Index Settings",
        "ℹ️ About & Architecture",
    ])

    with tab_provider:
        st.subheader("Configured LLM Provider")
        st.markdown(
            "ResearchLens AI runs on the **ResearchMind Gemini Backend** (`google-genai`), "
            "using Gemini models for grounded generation, Vision OCR, and cloud embeddings."
        )

        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.text_input("Active Provider", value=settings.llm_provider.upper(), disabled=True)
            st.text_input("Gemini Chat Model", value=settings.chat_model, disabled=True)
            key_val = settings.gemini_api_key
            key_masked = f"{key_val[:6]}...{key_val[-4:]}" if len(key_val) > 10 else "Not set"
            st.text_input("API Key Status", value=key_masked, disabled=True)

            with st.expander("🔑 Configure Gemini API Key & Model", expanded=not bool(key_val)):
                with st.form("rm_settings_form"):
                    new_key = st.text_input("Google / Gemini API Key", value="", type="password", placeholder="Paste AIza... to update")
                    chat_options = DEFAULT_CHAT_MODELS if settings.chat_model in DEFAULT_CHAT_MODELS else [settings.chat_model] + DEFAULT_CHAT_MODELS
                    new_model = st.selectbox("Primary Chat Model", chat_options, index=chat_options.index(settings.chat_model))
                    embed_options = DEFAULT_EMBED_MODELS if settings.embed_model in DEFAULT_EMBED_MODELS else [settings.embed_model] + DEFAULT_EMBED_MODELS
                    new_embed = st.selectbox("Embedding Model", embed_options, index=embed_options.index(settings.embed_model))
                    if st.form_submit_button("💾 Save Runtime Settings", use_container_width=True):
                        if new_key.strip():
                            settings.google_api_key = new_key.strip()
                        settings.chat_model = new_model
                        settings.embed_model = new_embed
                        settings.save()
                        st.success("Saved settings to data/settings.json")
                        st.rerun()

        with col_p2:
            st.markdown("##### Real-Time Provider Health Check")
            st.write("Executes an actual diagnostic ping to the configured Gemini backend.")
            if st.button("🔌 Run Live Health Check", type="primary", use_container_width=True):
                with st.spinner("Connecting to Gemini backend..."):
                    llm = get_llm_client(settings)
                    health = llm.health_check(live=True)
                    status = health.get("status", "error")
                    msg = health.get("message", "")
                    model = health.get("model", "Unknown")

                    if status == "healthy":
                        banner("success", "LLM Provider Connected", f"Successfully reached GEMINI backend with model `{model}` ({msg}).")
                    elif status == "warning":
                        banner("warning", "Provider Warning", msg)
                    elif status == "unconfigured":
                        banner("warning", "Provider Unconfigured", "Missing API key in `.env` or runtime settings. Expand the key panel to configure it.")
                    else:
                        banner("danger", "Connection Error", f"Failed to connect: {msg}", details=["Check network connectivity or API key quota."])

    with tab_retrieval:
        st.subheader("Hybrid Retrieval & Grounding Hyperparameters")
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            st.markdown("##### Dense & Sparse Indexing")
            st.text_input("Embedding Model", value=settings.embedding_model_name, disabled=True)
            st.text_input("Embedding Device", value=settings.embedding_device.upper(), disabled=True)
            st.text_input("Reranker Mode", value=settings.reranker_model_name, disabled=True)

        with col_r2:
            st.markdown("##### Passages & Fusions")
            st.number_input("Target Chunk Tokens", value=settings.chunk_size_tokens, disabled=True)
            st.number_input("Chunk Overlap Tokens", value=settings.chunk_overlap_tokens, disabled=True)
            st.number_input("Reciprocal Rank Fusion k", value=60, disabled=True)

        st.caption("Parameters are loaded from `.env` and `researchmind/config.py`.")

    with tab_about:
        st.subheader("About ResearchLens AI")
        st.markdown(
            """
            **ResearchLens AI** is an intelligent, evidence-grounded research paper analysis and comparative literature review platform.

            - **Version:** `1.2.0-researchmind`
            - **Architecture:** ResearchMind Hybrid Engine (PyMuPDF + Vision OCR • SQLite FTS5 BM25 + Gemini Embeddings • RRF Fusion • Quote Verification • Multi-Format Export)
            - **Design Philosophy:** Grounded, verifiable outputs. Every claim is attributed to physical pages with token-level quote confirmation.
            """
        )

    render_footer()


render_settings()
