# GuideBot

Chatbot asisten pengguna berbasis **RAG** (Retrieval-Augmented Generation) untuk panduan dasar **8 aplikasi produktivitas**: Notion, Canva, Word, Excel, Google Drive, Google Docs, Google Slides, dan Gmail. Seluruh jawaban bersumber dari dokumen panduan, sehingga risiko halusinasi diminimalkan.

- **Antarmuka**: Streamlit
- **Vector DB**: ChromaDB (persisten lokal di `chroma_db/`)
- **Embedding**: sentence-transformers `paraphrase-multilingual-MiniLM-L12-v2` (lokal, tanpa API key)
- **LLM**: Google Gemini `gemini-flash-lite-latest` (butuh `GOOGLE_API_KEY`)

## Instalasi

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

## Konfigurasi

Salin `.env.example` menjadi `.env`, lalu isi API key Gemini:

```
GOOGLE_API_KEY=isi_api_key_kamu
```

File `.env` **tidak boleh** di-commit ke GitHub (sudah masuk `.gitignore`). Tanpa API key, aplikasi tetap bisa membangun index panduan, namun jawaban LLM tidak dapat dibuat dan antarmuka akan menampilkan peringatan.

## Menjalankan

```bash
# 1. Bangun index Chroma dari dokumen panduan
.venv/Scripts/python.exe ingest.py

# 2. Jalankan antarmuka chat
.venv/Scripts/python.exe -m streamlit run app.py
```

Buka `http://localhost:8501` di browser.

Opsi `ingest.py`: `python ingest.py data/panduan_canva.txt` untuk mengindeks satu file saja. Tanpa argumen, seluruh file `data/panduan_<slug>.txt` diindeks. Perintah ini idempoten — collection dihapus lalu dibuat ulang, bukan menambahkan duplikat.

Regenerasi versi PDF dari file `.txt`:

```bash
.venv/Scripts/python.exe make_pdf.py
```

`make_pdf.py` memproses setiap `data/panduan_<slug>.txt` dan menulis `data/panduan_<slug>.pdf` dengan layout yang sama (judul di halaman pertama, tiap artikel pada halaman sendiri). Catatan: fpdf2 menyematkan `/CreationDate` pada metadata PDF, sehingga berkas PDF **tidak byte-identik** antar regenerate; isi teksnya deterministik.

## Struktur Folder

```
project/
├── data/
│   ├── panduan_notion.txt        # Sumber pengetahuan per aplikasi (satu file per aplikasi)
│   ├── panduan_notion.pdf        # Versi PDF dari isi yang sama
│   ├── panduan_canva.txt         # ... (dan seterusnya untuk 8 aplikasi)
│   ├── panduan_excel.txt
│   ├── panduan_google_drive.txt
│   ├── panduan_google_docs.txt
│   ├── panduan_google_slides.txt
│   ├── panduan_gmail.txt
│   ├── panduan_word.txt
│   └── test_questions.json       # Dataset evaluasi (30 pertanyaan)
├── docs/                      # PRD & ARCHITECTURE
├── chroma_db/                 # Index Chroma (dibuat otomatis, di-gitignore)
├── guidebot_core.py           # Inti RAG: ingestion multi-file, retrieval, prompt, LLM
├── ingest.py                  # CLI pembuatan index (semua aplikasi)
├── make_pdf.py                # CLI pembuatan PDF per aplikasi
├── app.py                     # Antarmuka Streamlit
├── tests/test_rag.py          # Self-check berbasis assert
├── requirements.txt
├── .env.example
└── README.md
```

Format heading artikel pada file panduan: `<APLIKASI> - ARTIKEL <N> - <JUDUL>`, contoh `CANVA - ARTIKEL 3 - MENGUBAH UKURAN DESAIN`. Label aplikasi dan nomor artikel dipakai sebagai metadata chunk.

## Cara Kerja

1. **Ingestion**: `ingest.py` membaca seluruh `data/panduan_<slug>.txt` (satu file per aplikasi), memecah teks menjadi chunk per artikel (±800 karakter, overlap ±100 karakter, dipotong pada batas kata), membuat embedding lokal, lalu menyimpan semuanya ke **satu** collection Chroma.
2. **Retrieval**: hybrid search — skor cosine digabung dengan skor leksikal (tumpang tindih kata kunci, bobot `FUSION_ALPHA = 0.5`), lalu diambil top-3 chunk.
3. **Generation**: chunk yang diambil disisipkan ke system prompt ketat. LLM hanya boleh menjawab dari konteks tersebut; bila informasinya tidak ada, ia menjawab *"Maaf, informasi tersebut tidak ditemukan dalam dokumen panduan yang tersedia."*
4. **Citations**: antarmuka menampilkan sumber per chunk dalam `expander`, lengkap dengan nama aplikasi, judul artikel, dan file sumber.

## Pengujian

```bash
.venv/Scripts/python.exe tests/test_rag.py
```

Script ini memakai `assert` biasa (tanpa pytest) dan memakai folder Chroma sementara, jadi index asli tidak tersentuh. Tidak memerlukan API key.

## Catatan

- **Status per aplikasi**: sidebar menampilkan jumlah chunk total dan rincian jumlah chunk per aplikasi (dari `index_summary()`), sehingga terlihat langsung berapa Knowledge Base yang terbagi ke 8 aplikasi.
- **Embedding lokal**: model `paraphrase-multilingual-MiniLM-L12-v2` mendukung bahasa Indonesia dan diunduh sekali dari Hugging Face (~470 MB), lalu tersimpan di cache lokal.
- **LLM**: Gemini 2.5 Flash. Semua pemanggilan dibungkus exception `LLMUnavailable`, sehingga key kosong atau kegagalan API ditampilkan sebagai pesan, bukan crash.

## Troubleshooting

| Gejala | Penyebab & Solusi |
| :--- | :--- |
| "Index kosong" di sidebar | Index belum dibuat. Jalankan `python ingest.py`, atau tekan **Rebuild Index** di sidebar. |
| Gagal download model embedding | Koneksi HF terputus / tidak ada internet. Jalankan ulang setelah jaringan tersedia; model otomatis tersimpan di cache. Error `symlink` hanya peringatan Windows, abaikan. |
| "GOOGLE_API_KEY belum diatur" | File `.env` belum dibuat atau belum diisi. Salin `.env.example` → `.env`, isi key, lalu jalankan ulang. |
| "Panggilan LLM gagal" | API key tidak valid, kuota habis, atau tidak ada model Gemini yang tersedia untuk key tersebut. |
| Jawaban kosong / index tidak terisi | Pastikan file panduan ada di `data/` dengan nama `panduan_<slug>.txt` (satu per aplikasi). |
| Rincian per aplikasi di sidebar kosong | Index lama (single-app) belum di-build ulang. Jalankan `python ingest.py` agar metadata `app` terisi. |
