"""Self-check RAG GuideBot tanpa framework: python tests/test_rag.py

Memakai assert biasa; keluar dengan kode != 0 bila ada kegagalan.
Tidak memerlukan GOOGLE_API_KEY.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import guidebot_core as core

PANDUAN = (
    "PANDUAN FIKTUR NOTION\n"
    "Panduan Dasar Resmi untuk Pengguna Pemula\n"
    "\n"
    "NOTION - ARTIKEL 1 - MENYALIN BLOK\n"
    "Setiap blok dapat diduplikasi dengan pintasan Ctrl+Shift+D. "
    "Duplikat muncul tepat di bawah blok asli. "
    "Menu klik kanan juga menyediakan opsi Duplicate.\n"
    "\n"
    "NOTION - ARTIKEL 2 - MENCARI HALAMAN\n"
    "Pencarian cepat dibuka dengan Ctrl+P lalu ketik kata kunci. "
    "Hasil pencarian ditampilkan di panel kiri.\n"
)

CANVA = (
    "PANDUAN FIKTUR CANVA\n"
    "Panduan Dasar Resmi untuk Pengguna Pemula\n"
    "\n"
    "CANVA - ARTIKEL 1 - MENGUBAH UKURAN DESAIN\n"
    "Ukuran design diubah lewat tombol Resize di toolbar atas. "
    "Pilihan ukuran preset seperti Instagram Story tersedia di daftar. "
    "Ukuran kustom ditulis pada kolom Custom size.\n"
    "\n"
    "CANVA - ARTIKEL 2 - MENGUNDUH DESAIN\n"
    "Desain diunduh melalui tombol Share lalu pilih Download. "
    "Berkas PNG dapat dipilih dari menu File type. "
    "Tombol Download menyimpan berkas ke folder komputer."
)

PERTANYAAN_NOTION = "Bagaimana cara menyalin blok duplikat di Notion?"
PERTANYAAN_CANVA = "Bagaimana cara mengubah ukuran design di Canva?"


def main() -> int:
    # Arahkan modul ke folder Chroma sementara supaya index asli tidak tersentuh.
    temp_dir = Path(tempfile.mkdtemp(prefix="guidebot_test_"))
    core.CHROMA_DIR = str(temp_dir / "chroma_db")
    core.DATA_DIR = str(temp_dir / "data")
    Path(core.DATA_DIR).mkdir(parents=True, exist_ok=True)

    notion = Path(core.DATA_DIR) / "panduan_notion.txt"
    canva = Path(core.DATA_DIR) / "panduan_canva.txt"
    notion.write_text(PANDUAN, encoding="utf-8")
    canva.write_text(CANVA, encoding="utf-8")

    # (a) ingestion multi-file: dua aplikasi terindeks
    ingest_result = core.ingest()
    assert ingest_result["documents"] > 0, f"chunk kosong: {ingest_result}"
    assert len(ingest_result["sources"]) == 2, f"sumber tidak lengkap: {ingest_result['sources']}"
    assert set(ingest_result["per_app"]) == {"NOTION", "CANVA"}, ingest_result["per_app"]
    print(
        f"OK (a) ingestion multi-file menghasilkan {ingest_result['documents']} chunk dari 2 aplikasi"
    )

    # (b) chunk dari kedua file, teks chunk diawali "<APP> - ARTIKEL N - ..."
    chunks = core.chunk_text(PANDUAN) + core.chunk_text(CANVA)
    assert len(chunks) > 0, "chunking menghasilkan 0 chunk"
    for chunk in chunks:
        head = chunk.split("\n", 1)[0]
        assert head.startswith(("NOTION - ARTIKEL ", "CANVA - ARTIKEL ")), head
    assert any(c.startswith("NOTION - ARTIKEL ") for c in chunks)
    assert any(c.startswith("CANVA - ARTIKEL ") for c in chunks)
    print(f"OK (b) {len(chunks)} chunk dari 2 file, tiap chunk diawali '<APP> - ARTIKEL N - ...'")

    # (c) metadata chunk: app dan article terisi benar
    store = core.build_vectorstore()
    data = store.get()
    metas = data["metadatas"]
    contents = data["documents"]
    assert len(metas) == ingest_result["documents"], f"jumlah tersimpan != chunk: {len(metas)}"
    for meta, content in zip(metas, contents):
        assert meta.get("app") in {"NOTION", "CANVA"}, meta
        assert str(meta.get("article", "")).startswith("ARTIKEL "), meta
        assert meta.get("source"), meta
        assert meta.get("chunk", 0) >= 1, meta
        assert content.startswith(f"{meta['app']} - {meta['article']}"), content[:80]
    print(f"OK (c) metadata {len(metas)} chunk memuat app + article yang benar")

    # (d) panjang chunk masuk akal (tidak kosong, tidak melebihi batas + toleransi)
    for chunk in chunks:
        assert chunk.strip(), "ada chunk kosong"
        assert len(chunk) <= core.CHUNK_SIZE * 2, f"chunk terlalu panjang: {len(chunk)}"
    print(
        f"OK (d) panjang chunk {min(map(len, chunks))}-{max(map(len, chunks))} karakter, "
        f"tidak ada chunk kosong"
    )

    # (e) retrieval: <= k dokumen dan memuat frasa dari aplikasi yang tepat
    docs_notion = core.retrieve(PERTANYAAN_NOTION, k=2)
    assert len(docs_notion) <= 2, f"terlalu banyak dokumen: {len(docs_notion)}"
    assert len(docs_notion) > 0, "retrieval tidak mengembalikan dokumen"
    gabung = " ".join(d.page_content for d in docs_notion)
    assert "Ctrl+Shift+D" in gabung, f"frasa kunci Notion tidak ditemukan di: {gabung[:200]}"
    assert any(d.metadata.get("app") == "NOTION" for d in docs_notion), [
        d.metadata.get("app") for d in docs_notion
    ]

    docs_canva = core.retrieve(PERTANYAAN_CANVA, k=2)
    gabung_canva = " ".join(d.page_content for d in docs_canva)
    assert "Resize" in gabung_canva, f"frasa kunci Canva tidak ditemukan di: {gabung_canva[:200]}"
    assert any(d.metadata.get("app") == "CANVA" for d in docs_canva), [
        d.metadata.get("app") for d in docs_canva
    ]
    print("OK (e) retrieval menemukan frasa kunci dari fixture aplikasi yang benar")

    # (f) prompt memuat system prompt, konteks berlabel aplikasi, dan pertanyaan
    prompt = core.build_prompt(PERTANYAAN_NOTION, docs_notion)
    assert core.SYSTEM_PROMPT.split("{context}")[0] in prompt, "system prompt hilang"
    assert prompt.count("{context}") == 0 and prompt.count("{question}") == 0, "placeholder belum terisi"
    assert PERTANYAAN_NOTION in prompt, "pertanyaan tidak masuk prompt"
    assert docs_notion[0].page_content[:40] in prompt, "konteks tidak masuk prompt"
    assert "Sumber: NOTION — ARTIKEL" in prompt, "label aplikasi tidak masuk konteks"
    assert "notion.txt" in prompt, "file sumber tidak masuk konteks"
    print("OK (f) prompt memuat system prompt, konteks berlabel aplikasi, dan pertanyaan")

    # (g) kontrak answer()/llm_only_answer() dengan LLM tiruan (tanpa API key)
    class StubLLM:
        """LLM tiruan: menjawab normal atau menolak."""

        def __init__(self, refuse: bool = False) -> None:
            self.refuse = refuse

        def invoke(self, prompt: str):
            content = (
                core.REFUSAL_TEXT
                if self.refuse
                else 'Klik tombol "New page" di sidebar kiri.'
            )
            return type("R", (), {"content": content})()

    core.get_llm = lambda: StubLLM(refuse=False)
    hasil = core.answer("Gimana cara bikin halaman baru di Notion?")
    assert set(hasil) == {"answer", "sources", "refused"}, hasil.keys()
    assert hasil["refused"] is False, hasil
    assert 0 < len(hasil["sources"]) <= core.TOP_K, len(hasil["sources"])
    for sumber in hasil["sources"]:
        assert {"text", "source", "page", "app", "article"} <= set(sumber), sumber.keys()
        assert sumber["app"], sumber
        assert sumber["article"], sumber
    print(f"OK (g) answer() mengembalikan {len(hasil['sources'])} sumber, refused=False")

    core.get_llm = lambda: StubLLM(refuse=True)
    tolak = core.answer("Bagaimana cuaca di Jakarta besok?")
    assert tolak["refused"] is True, tolak
    assert isinstance(core.llm_only_answer("test"), str)
    print("OK (g) answer() menandai penolakan (refused=True) dan llm_only_answer() jalan")

    # (h) index_summary() membaca jumlah chunk per aplikasi dari index
    ringkasan = core.index_summary()
    assert ringkasan == ingest_result["per_app"], f"index_summary != per_app: {ringkasan}"
    assert sum(ringkasan.values()) == ingest_result["documents"], ringkasan
    print(f"OK (h) index_summary() = {ringkasan}")

    shutil.rmtree(temp_dir, ignore_errors=True)
    print("OK semua pemeriksaan")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
