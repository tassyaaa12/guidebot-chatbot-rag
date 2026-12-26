"""GuideBot — antarmuka chat RAG berbasis Streamlit (FR-02..FR-05)."""

from __future__ import annotations

import streamlit as st

from guidebot_core import (
    LLMUnavailable,
    answer,
    index_size,
    index_summary,
    ingest,
    llm_available,
)

st.set_page_config(page_title="GuideBot", page_icon="🤖", layout="centered")
st.title("🤖 GuideBot")
st.caption("Asisten panduan pengguna — jawaban bersumber dari dokumen panduan aplikasi.")

# --- Sidebar: status index & tombol rebuild ---------------------------------
with st.sidebar:
    st.header("Status Sistem")
    jumlah = index_size()
    if jumlah > 0:
        st.success(f"Index siap: {jumlah} chunk tersimpan.")
    else:
        st.warning("Index kosong. Jalankan `python ingest.py` untuk membangun index.")

    per_app = index_summary()
    if per_app:
        st.subheader("Rincian per Aplikasi")
        st.table(
            [
                {"Aplikasi": app, "Jumlah chunk": count}
                for app, count in sorted(per_app.items())
            ]
        )

    if st.button("🔄 Rebuild Index", use_container_width=True):
        with st.spinner("Membangun ulang index..."):
            try:
                hasil = ingest()
                st.success(f"Index dibangun ulang: {hasil['documents']} chunk.")
                if hasil.get("per_app"):
                    for app, count in sorted(hasil["per_app"].items()):
                        st.caption(f"{app}: {count} chunk")
            except Exception as exc:
                st.error(f"Gagal membangun index: {exc}")

    st.divider()
    st.caption("Embedding lokal (sentence-transformers), LLM: Gemini.")

api_ok = llm_available()
if not api_ok:
    st.warning(
        "GOOGLE_API_KEY belum diatur, sehingga jawaban LLM tidak dapat dibuat. "
        "Isi file `.env` lalu jalankan ulang aplikasi. "
        "Anda tetap dapat membangun index panduan."
    )

# --- Riwayat chat sesi -------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []


def tampilkan_sumber(sources: list[dict]) -> None:
    """Tampilkan tiap potongan sumber sebagai expander (FR-05)."""
    for number, sumber in enumerate(sources, start=1):
        app = sumber.get("app") or "-"
        artikel = sumber.get("article") or "-"
        label = f"{app} — {artikel}"
        with st.expander(f"📄 Sumber {number} — {label}"):
            st.caption(f"Aplikasi: {app}")
            st.caption(f"Artikel: {artikel}")
            st.caption(f"File: {sumber['source']}")
            if sumber.get("page"):
                st.caption(f"Halaman: {sumber['page']}")
            st.text(sumber["text"])


for pesan in st.session_state.messages:
    with st.chat_message(pesan["role"]):
        st.markdown(pesan["content"])
        if pesan["role"] == "assistant" and pesan.get("sources"):
            tampilkan_sumber(pesan["sources"])

# --- Input pertanyaan ---------------------------------------------------------
if jumlah == 0:
    st.info(
        "Index panduan belum ada. Jalankan `python ingest.py` di terminal, "
        "lalu tekan **Rebuild Index** di sidebar."
    )

prompt = st.chat_input(
    "Tanyakan apa saja tentang panduan aplikasi...", disabled=not api_ok
)

if prompt:
    if not api_ok:
        st.error("Pertanyaan tidak dapat diproses tanpa GOOGLE_API_KEY.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("GuideBot sedang mencari jawaban..."):
                try:
                    hasil = answer(prompt)
                except LLMUnavailable as exc:
                    st.error(f"GuideBot tidak dapat menjawab: {exc}")
                    hasil = None
            if hasil:
                st.markdown(hasil["answer"])
                if hasil.get("sources"):
                    st.caption(f"Sumber: {len(hasil['sources'])} potongan dokumen")
                    tampilkan_sumber(hasil["sources"])
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": hasil["answer"],
                        "sources": hasil.get("sources", []),
                    }
                )
