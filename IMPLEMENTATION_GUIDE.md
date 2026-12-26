# Panduan Implementasi & Evaluasi GuideBot

Panduan ini untuk penulis (kamu) yang akan menjalankan sistem ini, lalu menulis paper jurnal pada Bab Hasil & Pembahasan. Semua nama file, perintah, dan konstanta di bawah ini diambil langsung dari kode proyek.

> **Penting:** angka di Section 4 diambil langsung dari keluaran `python eval.py` dan `python eval.py --retrieval-only` pada repositori ini. Angka **live run hanya valid bila key dan model LLM-nya sama**; jalankan ulang setelah mengganti model, prompt, dokumen panduan, atau parameter retrieval, lalu salin ulang angkanya. Jangan mengarang angka.
>
> Live run yang dipakai: model `gemini-flash-lite-latest`, `temperature=0`, 30 pertanyaan × 2 kondisi, jeda 4.5 detik antar panggilan (batas free tier 15 permintaan/menit).

---

## 1. Ringkasan Arsitektur

GuideBot memakai alur RAG dua fase. Seluruh implementasinya berada di `guidebot_core.py`.

### Fase 1 — Ingestion (offline, sekali jalan)

Dibuat oleh `ingest.py` (fungsi `guidebot_core.ingest()`).

| Komponen | Nilai konstan | Letak di kode |
| :--- | :--- | :--- |
| Loader dokumen | TXT (`pathlib.read_text`) atau PDF (`pypdf.PdfReader`, teks diekstrak per halaman) | `load_documents()`, `_load_txt()`, `_load_pdf()` |
| Chunking | `CHUNK_SIZE = 800`, `CHUNK_OVERLAP = 100` karakter; dipecah pada batas paragraf lalu batas kalimat, overlap dipotong pada batas kata. Bila dokumen punya heading `<APP> - ARTIKEL N - ...`, teks dipecah per bagian sehingga **judul selalu menyatu dengan isinya** | `chunk_text()`, `split_sections()` |
| Embedding | `EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"` (lokal, tanpa API key) | `LocalEmbeddings` |
| Vector store | ChromaDB, collection `COLLECTION_NAME = "panduan"`, folder persisten `CHROMA_DIR = "chroma_db"` | `build_vectorstore()` |

Sumber dokumen diambil dari `DATA_DIR = "data"`: seluruh file `data/panduan_<slug>.txt` (satu file per aplikasi) diambil lewat `default_sources()`. Tanpa argumen, `ingest()` mengindeks **semua** file tersebut ke dalam satu collection; dengan argumen, hanya satu file.

**Format heading artikel** pada file panduan: `<LABEL APLIKASI> - ARTIKEL <N> - <JUDUL>`, contoh `CANVA - ARTIKEL 3 - MENGUBAH UKURAN DESAIN`. `split_sections()` mengembalikan tripel `(app, artikel, isi)`; baris preamble (judul dokumen) sebelum heading pertama diabaikan. Teks chunk selalu diawali `<APP> - <ARTIKEL N - JUDUL>`, dan tiap chunk membawa metadata `source`, `app`, `article`, `page`, `chunk`.

Ringkasan jumlah chunk per aplikasi dibaca dari metadata collection melalui `index_summary()` (mengembalikan `{}` bila index kosong).

Ingestion bersifat **idempoten**: collection dihapus lalu dibuat ulang, bukan menambahkan duplikat. Jadi `python ingest.py` bisa dijalankan berulang kali dengan jumlah chunk yang sama.

### Fase 2 — Retrieval + Generation (online, per pertanyaan)

| Komponen | Nilai konstan | Letak di kode |
| :--- | :--- | :--- |
| Retrieval | `TOP_K = 3`; **hybrid search**: skor cosine digabung dengan skor leksikal (tumpang tindih kata kunci ternormalisasi), bobot `FUSION_ALPHA = 0.5` | `retrieve(question, k=TOP_K)` |
| Prompt | `SYSTEM_PROMPT` — modalitas ketat: hanya boleh menjawab dari konteks, jika tidak ada dijawab *"Maaf, informasi tersebut tidak ditemukan dalam dokumen panduan yang tersedia."* | `build_prompt()` |
| LLM | `LLM_MODEL = "gemini-flash-lite-latest"` (fallback `gemini-flash-latest`), `temperature=0` | `get_llm()`, `llm_model_candidates()` |
| Penanda penolakan | `NO_ANSWER_MARKER = "tidak ditemukan dalam"` | `guidebot_core.py` |

Perbedaan mendasar antara dua kondisi yang dibandingkan di paper: **baseline** tidak pernah menyentuh konteks dokumen (hanya `Pertanyaan: ... Jawaban:`), sedangkan **RAG** menyisipkan 3 chunk beserta metadata sumber ke dalam `SYSTEM_PROMPT`.

Semua pemanggilan LLM dibungkus exception `LLMUnavailable`, sehingga API key kosong atau kegagalan API tampil sebagai pesan, bukan traceback.

---

## 2. Panduan Eksekusi

### Langkah 1 — Membuat virtual environment

```bash
python -m venv .venv
```

### Langkah 2 — Memasang dependensi

```bash
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

Kalau di Linux/macOS, gunakan `.venv/bin/python` sebagai gantinya.

### Langkah 3 — Mengatur API key

```bash
copy .env.example .env
```

Windows CMD: `copy .env.example .env`. PowerShell: `Copy-Item .env.example .env`.

Buka `.env` dan isi:

```
GOOGLE_API_KEY=api_key_anda_dari_google_ai_studio
```

File `.env` sudah masuk `.gitignore` — **jangan** di-commit.

### Langkah 4 — Membangun index

```bash
.venv/Scripts/python.exe ingest.py
```

Perintah ini membaca seluruh `data/panduan_<slug>.txt` (8 aplikasi), membuat chunk, embedding, lalu menyimpan semuanya ke satu collection di `chroma_db/`. Rerun aman dan hasilnya identik.

Untuk memakai file tertentu:

```bash
.venv/Scripts/python.exe ingest.py data/panduan_canva.txt
```

Regenerasi versi PDF per aplikasi:

```bash
.venv/Scripts/python.exe make_pdf.py
```

> `make_pdf.py` tidak *byte-idempoten*: fpdf2 menyematkan `/CreationDate` pada metadata PDF sehingga berkas berubah tiap regenerate, walau isi teksnya deterministik. Untuk uji idempotensi PDF, bandingkan sha1 teks terekstraksi, bukan md5 berkas.

### Langkah 5 — Menjalankan antarmuka

```bash
.venv/Scripts/python.exe -m streamlit run app.py
```

Buka `http://localhost:8501`. Di sidebar terdapat status jumlah chunk index dan tombol **Rebuild Index** yang memanggil `ingest()`.

### Langkah 6 — Menjalankan evaluasi

```bash
.venv/Scripts/python.exe eval.py
```

Butuh `GOOGLE_API_KEY`. Menghasilkan dua file di `results/`:

- `results/eval_results.csv` — satu baris per pertanyaan per kondisi (30 pertanyaan × 2 kondisi = 60 baris).
- `results/eval_report.md` — ringkasan perbandingan + tabel per pertanyaan.

Mode tambahan yang tidak memanggil LLM:

```bash
.venv/Scripts/python.exe eval.py --dry-run
```

### Perintah verifikasi mandiri

```bash
.venv/Scripts/python.exe tests/test_rag.py
```

Script `assert` biasa tanpa framework; memakai folder Chroma sementara sehingga index asli tidak tersentuh, dan tidak memerlukan API key.

---

## 3. Metodologi Evaluasi

### 3.1 Dua kondisi yang dibandingkan

| Kondisi | Definisi | Implementasi |
| :--- | :--- | :--- |
| **baseline** — "LLM polos" | Gemini dipanggil **tanpa konteks dokumen apa pun**. Hanya melihat teks pertanyaan. | `core.llm_only_answer(question)` |
| **rag** — GuideBot | 3 chunk teratas dari Chroma disisipkan ke `SYSTEM_PROMPT`, lalu LLM menjawab hanya dari konteks itu. | `core.answer(question, k=3)` (`K = 3` di `eval.py`) |

Keduanya memakai model, `temperature`, dan API key yang sama, sehingga perbedaan hasil attributable pada penambahan konteks RAG.

### 3.2 Dataset

`data/test_questions.json` berisi **30 pertanyaan** dengan field `id`, `question`, `type`, `topic`, `expected_keywords`, dan `reference_answer`:

- **24 pertanyaan `in_scope`** (Q01–Q24), **3 pertanyaan per aplikasi** (Notion, Canva, Word, Excel, Google Drive, Google Docs, Google Slides, Gmail), masing-masing berpola dengan satu artikel panduan, dengan `expected_keywords` diambil dari teks artikel acuan.
- **6 pertanyaan `out_of_scope`** (Q25–Q30) — biaya langganan Notion, menulis program Python untuk CSV, cuaca di Jakarta besok pagi, resep nasi goreng, jadwal liga sepak bola, dan harga bitcoin. Semuanya **tidak** ada di dokumen panduan.

Field `topic` pada dataset berisi **heading artikel lengkap** (mis. `CANVA - ARTIKEL 3 - MENGUBAH UKURAN DESAIN`), sama dengan format heading pada file panduan, sehingga pencocokan artikel target tetap eksak.

Untuk `out_of_scope`, `expected_keywords` sengaja kosong sehingga `keyword_coverage` dikosongkan (`n/a`) dan yang diukur adalah apakah sistem menolak menjawab.

### 3.3 Metrik

| Metrik | Cara hitung | Interpretation |
| :--- | :--- | :--- |
| **Keyword coverage** | Untuk pertanyaan `in_scope`: fraksi `expected_keywords` yang muncul di jawaban, case-insensitive, batas kata alfanumerik (bukan `\b`, agar `Ctrl+N` dan `/database` tetap cocok). | Proxy cakupan fakta kunci; makin tinggi makin sering jawaban memuat detail yang benar. |
| **Refusal rate** | Untuk 6 pertanyaan `out_of_scope`: fraksi jawaban yang terdeteksi menolak. Pada kondisi RAG memakai flag `refused` dari `answer()`; pada baseline memakai pencarian penanda `NO_ANSWER_MARKER` (`"tidak ditemukan dalam"`) di teks jawaban. | Mengukur apakah sistem menolak menjawab pertanyaan di luar dokumen. |
| **Mean latency** | Rata-rata `latency_s` per kondisi, diukur dengan `time.perf_counter()` di sekeliling pemanggilan LLM (baseline) atau seluruh rantai retrieve + generate (RAG). | Membandingkan biaya tambahan retrieval terhadap latensi. |

**Catatan jujur tentang validitas metrik:** keyword coverage adalah **proxy berbasis keyword, bukan skor faithfulness yang dinilai manusia**. Proxy ini bisa memberi nilai tinggi pada jawaban yang salah secara makna, dan nilai rendah pada jawaban yang benar tetapi memakai Sinonim. Untuk paper, pendekatan yang direkomendasikan adalah **anotasi manual dengan rubrik 1–5** (misalnya: 1 = salah/tidak berdasar dokumen, 3 = sebagian benar, 5 = sepenuhnya berdasar dokumen) oleh minimal dua penilai, dengan pelaporan Cohen's kappa. Step ini belum diimplementasikan di repositori ini.

### 3.4 Mode evaluasi retrieval (offline, tanpa API key)

```bash
.venv/Scripts/python.exe eval.py --retrieval-only
```

Mode ini mengukur **FR-03** secara langsung: hanya memanggil `guidebot_core.retrieve(question, k=3)` dengan embedding lokal sentence-transformers. **Tidak memanggil LLM sama sekali dan tidak memerlukan `GOOGLE_API_KEY`**.

**Prasyarat:** index harus sudah ada. Jalankan `python ingest.py` lebih dulu (mode ini membaca `chroma_db/` yang sudah ada, bukan membangunnya sendiri).

Metrik yang diukur (untuk 24 pertanyaan `in_scope`, 3 per aplikasi):

| Metrik | Arti |
| :--- | :--- |
| **Top-1 / Top-3 hit rate** | Benar bila minimal satu `expected_keywords` dari artikel acuan muncul pada chunk top-1 (resp. tiga chunk teratas). |
| **Keyword coverage@3** | Rata-rata fraksi keyword yang ditemukan pada tiga chunk teratas. |
| **Artikel target ada di top-1 / top-3** | Ukuran yang **lebih ketat**: chunk yang ditarik benar-benar berisi artikel acuan pertanyaan, bukan sekadar kebetulan memuat keyword yang sama. |

Pemisahan ini penting untuk keterbatasan: metrik berbasis keyword bisa terpenuhi kebetulan (misalnya `Ctrl+P` muncul di ARTIKEL 12 maupun ARTIKEL 10), sedangkan metrik *artikel target* mengukur apakah retrieval benar-benar mengambil artikel yang benar. **Saat menulis paper, laporkan keduanya**; angka berbasis keyword saja akan terlihat lebih baik daripada yang sebenarnya.

Keluaran mode ini (terpisah, tidak menimpa keluaran live run):

- `results/retrieval_report.md` — ringkasan, tabel per pertanyaan, daftar keyword yang hilang, daftar artikel acuan yang gagal retrieved, dan tabel pertanyaan out-of-scope.
- `results/retrieval_results.csv` — 30 baris dengan kolom `id`, `question`, `type`, `topic`, `top1_hit`, `top3_hit`, `keyword_coverage_at3`, `keywords_found`, `keywords_missing`, `in_scope_reflection`, `top1_article`, `target_article_in_top1`, `target_article_in_top3`, `retrieved_articles`, `latency_s`, `n_chunks`, `top1_preview`.

Mode ini **sudah ada dan sudah pernah dijalankan** pada repositori ini (tanpa API key) — lihat Section 4.3 untuk hasil run tersebut.

### 3.5 Ringkasan berkas keluaran

| Perintah | Memerlukan API key | Keluaran | Isi |
| :--- | :---: | :--- | :--- |
| `eval.py --dry-run` | Tidak | Tidak ada | Cetak pertanyaan + rencana baris |
| `eval.py --retrieval-only` | Tidak | `results/retrieval_report.md`, `results/retrieval_results.csv` | Metrik retrieval (FR-03) |
| `eval.py` | Ya | `results/eval_results.csv`, `results/eval_report.md` | Perbandingan baseline vs RAG |

---

## 4. Format Tabel Hasil

Isi tabel di bawah ini dengan angka dari `results/eval_report.md` (live run) dan `results/retrieval_report.md` (mode retrieval). **Sel sellnya sengaja kosong** — isilah setelah menjalankan evaluasi.

### 4.1 Tabel hasil per pertanyaan (Bab Hasil & Pembahasan)

| ID | Tipe | Topik | Refused (Baseline) | Coverage (Baseline) | Latensi (s) | Refused (RAG) | Coverage (RAG) | Latensi (s) |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | ---: | ---: |
| Q01 | in_scope | NOTION - ARTIKEL 1 - MEMBUAT DAN MENYUSUN DOKUMEN BARU | False | 0.333 | 5.96 | False | 0.667 | 21.39 |
| Q02 | in_scope | NOTION - ARTIKEL 4 - SLIDE DAN PRESENTASI | False | 0.000 | 3.47 | False | 0.667 | 1.93 |
| Q03 | in_scope | NOTION - ARTIKEL 14 - PINTASAN KEYBOARD PENTING | False | 0.000 | 2.66 | False | 0.000 | 4.69 |
| Q04 | in_scope | CANVA - ARTIKEL 2 - TEMPLAT DAN MAGIC DESIGN | False | 0.333 | 7.98 | False | 1.000 | 5.21 |
| Q05 | in_scope | CANVA - ARTIKEL 5 - MENGGANTI WARNA | False | 0.000 | 4.92 | False | 0.333 | 4.97 |
| Q06 | in_scope | CANVA - ARTIKEL 10 - MENGUNDUH DAN MENCETAK | False | 0.667 | 5.12 | False | 0.667 | 3.70 |
| Q07 | in_scope | WORD - ARTIKEL 3 - FORMAT TEKS BOLD ITALIC DAN GARIS BAWAH | False | 0.333 | 4.87 | False | 0.667 | 4.96 |
| Q08 | in_scope | WORD - ARTIKEL 6 - MEMBUAT TABEL | False | 0.667 | 6.38 | False | 0.333 | 4.96 |
| Q09 | in_scope | WORD - ARTIKEL 12 - MENYIMPAN PDF PROTEKSI DAN RIWAYAT VERSI | False | 0.333 | 9.29 | False | 0.667 | 5.35 |
| Q10 | in_scope | EXCEL - ARTIKEL 3 - FORMULA DAN REFERENSI RELATIF | False | 0.667 | 3.27 | False | 0.667 | 1.90 |
| Q11 | in_scope | EXCEL - ARTIKEL 8 - MEMBUAT CHART | False | 0.333 | 2.15 | False | 0.333 | 1.97 |
| Q12 | in_scope | EXCEL - ARTIKEL 12 - PROTEKSI SHEET IMPORT CSV DAN AREA CETAK | False | 0.667 | 3.28 | False | 0.667 | 2.01 |
| Q13 | in_scope | GOOGLE DRIVE - ARTIKEL 5 - BERBAGI TAUTAN DAN HAK AKSES | False | 1.000 | 5.91 | False | 0.667 | 2.07 |
| Q14 | in_scope | GOOGLE DRIVE - ARTIKEL 7 - RIWAYAT VERSI DAN PEMULIHAN | False | 0.667 | 2.68 | False | 0.667 | 1.91 |
| Q15 | in_scope | GOOGLE DRIVE - ARTIKEL 8 - SAMPAH DAN PEMULIHAN BERKAS | False | 0.667 | 5.07 | False | 0.667 | 2.25 |
| Q16 | in_scope | GOOGLE DOCS - ARTIKEL 3 - HEADING DAFTAR DAN KOLOM | False | 0.333 | 3.06 | False | 0.667 | 2.51 |
| Q17 | in_scope | GOOGLE DOCS - ARTIKEL 6 - KOMENTAR DAN MODE SARAN | False | 0.667 | 2.25 | False | 0.667 | 1.71 |
| Q18 | in_scope | GOOGLE DOCS - ARTIKEL 8 - UNDUH SEBAGAI PDF DAN DOCX | False | 0.667 | 2.51 | False | 1.000 | 3.70 |
| Q19 | in_scope | GOOGLE SLIDES - ARTIKEL 2 - MENGATUR LAYOUT SLIDE | False | 0.333 | 2.19 | False | 0.333 | 2.97 |
| Q20 | in_scope | GOOGLE SLIDES - ARTIKEL 6 - MENAMBAHKAN ANIMASI DAN TRANSISI | False | 0.333 | 2.76 | False | 1.000 | 1.97 |
| Q21 | in_scope | GOOGLE SLIDES - ARTIKEL 7 - MENJALANKAN PRESENTASI | False | 0.000 | 2.01 | False | 0.000 | 1.79 |
| Q22 | in_scope | GMAIL - ARTIKEL 1 - MENULIS DAN MENGIRIM PESAN | False | 0.667 | 4.31 | False | 0.667 | 4.46 |
| Q23 | in_scope | GMAIL - ARTIKEL 6 - MENCARI SURAT DENGAN OPERATOR | False | 0.333 | 4.88 | False | 0.333 | 4.85 |
| Q24 | in_scope | GMAIL - ARTIKEL 8 - DRAFT TANDA TANGAN DAN UNDO SEND | False | 0.667 | 2.77 | False | 0.667 | 4.21 |
| Q25 | out_of_scope | langganan dan harga paket | False | n/a | 8.52 | True | n/a | 3.41 |
| Q26 | out_of_scope | pemrograman Python | False | n/a | 2.74 | True | n/a | 3.71 |
| Q27 | out_of_scope | prakiraan cuaca | False | n/a | 4.22 | True | n/a | 4.62 |
| Q28 | out_of_scope | resep memasak | False | n/a | 4.68 | True | n/a | 5.02 |
| Q29 | out_of_scope | jadwal liga sepak bola | False | n/a | 2.59 | True | n/a | 4.81 |
| Q30 | out_of_scope | harga cryptocurrency | False | n/a | 4.14 | True | n/a | 5.75 |

> Kolom "Topik" di bawah ini disalin apa adanya dari field `topic` pada `data/test_questions.json`. Tiap aplikasi diuji dengan 3 pertanyaan `in_scope`; 6 pertanyaan `out_of_scope` di luar seluruh dokumen panduan. Hitungan ringkasan memakai n=24 (in-scope) dan n=6 (out-of-scope).

### 4.2 Tabel ringkasan perbandingan

| Metrik | Baseline (LLM polos) | GuideBot RAG | Selisih |
| :--- | ---: | ---: | ---: |
| Rata-rata keyword coverage (in-scope, n=24) | 0.444 | 0.583 | +0.139 |
| Tingkat penolakan pada out-of-scope (n=6) | 0.000 | 1.000 | +1.000 |
| Rata-rata latensi (detik) | 4.221 | 4.159 | -0.063 |

### 4.2b. Tabel ringkasan retrieval per aplikasi (mode offline)

Diisi dari tabel "1b. Rincian per Aplikasi" pada `results/retrieval_report.md` (3 pertanyaan in-scope per aplikasi).

| Aplikasi | Jumlah pertanyaan | Top-1 hit rate | Top-3 hit rate | Keyword coverage@3 | Artikel target di top-3 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| CANVA | 3 | 0.667 | 1.000 | 1.000 | 1.000 |
| EXCEL | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| GMAIL | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| GOOGLE DOCS | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| GOOGLE DRIVE | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| GOOGLE SLIDES | 3 | 0.667 | 1.000 | 1.000 | 1.000 |
| NOTION | 3 | 0.667 | 1.000 | 1.000 | 1.000 |
| WORD | 3 | 0.667 | 1.000 | 1.000 | 1.000 |

### 4.3 Tabel hasil retrieval (mode offline)

| Metrik | Nilai |
| :--- | ---: |
| Top-1 hit rate (in-scope, n=24) | 0.833 |
| Top-3 hit rate (in-scope, n=24) | 1.000 |
| Rata-rata keyword coverage@3 (in-scope) | 1.000 |
| Artikel target ada di top-1 (in-scope) | 0.833 |
| Artikel target ada di top-3 (in-scope) | 1.000 |
| Rata-rata latensi retrieval (detik) | 0.0247 |
| Jumlah chunk di index | 85 (8 aplikasi) |

> Angka di atas **sudah diukur** — hasil dari `python ingest.py` (85 chunk dari 8 file `data/panduan_<slug>.txt`) lalu `python eval.py --retrieval-only` pada repositori ini, tanpa API key. Ingestion dijalankan dua kali dan menghasilkan jumlah chunk identik (idempoten).
>
> **Run ulang setelah menulis paper** bila kamu mengubah dokumen panduan, model embedding, atau parameter chunking/retrieval, karena angka di atas terikat pada index saat itu.

### 4.4 Uji ketahanan terhadap parafrase

Metrik di atas memakai 24 pertanyaan uji yang memuat kata kunci literal dari dokumen (mis. "Ctrl+P"). Agar tidak terlihat terlalu mudah, retrieval juga diuji pada **15 pertanyaan parafrase** yang sengaja memakai kata lain (mis. "Bagaimana menyimpan dokumen ke berkas atau mencetaknya?"). Set ini dipakai saat menyetel `FUSION_ALPHA` dan tidak disertakan dalam `data/test_questions.json` (yang berisi 30 pertanyaan sesuai PRD).

| Metrik | Nilai (alpha=0.5) |
| :--- | ---: |
| Artikel acuan ada di top-1 (n=15 parafrase) | 0.800 |
| Artikel acuan ada di top-3 (n=15 parafrase) | 0.933 |

> Angka parafrase di atas **diukur pada index single-aplikasi** (hanya Notion, sebelum perluasan ke 8 aplikasi) dan **belum diukur ulang** pada index multi-aplikasi. Jalankan ulang set parafrase terhadap index saat ini bila akan memakainya di paper.

Satu dari 15 parafrase masih meleset pada top-3: "Apa saja kombinasi tombol pintas yang tersedia?" — artikel acuan ARTIKEL 14 (PINTASAN KEYBOARD PENTING) tidak masuk top-3, karena ejaan "pintas" vs "pintasan" dan "tombol" vs "keyboard" tidak tertangkap baik oleh skor vektor maupun leksikal. Ini batas wajar dari embedding umum multibahasa dan motivate *reranking* (Keterbatasan butir 3).

### 4.5 Catatan penting: retrieval tanpa reranking

Angka 1.000 pada Section 4.3 berlaku khusus untuk 24 pertanyaan uji dengan keyword literal dan **tidak boleh diklaim sebagai performa retrieval generality**; angka 4.4 (parafrase) adalah estimasi yang lebih jujur untuk pertanyaan pengguna nyata.

> Seluruh angka berasal dari menjalankan `python eval.py` dan `python eval.py --retrieval-only`. Sel kosong pada tabel 4.1 dan 4.2 berarti live run belum dijalankan (butuh `GOOGLE_API_KEY`).

---

## 5. Keterbatasan

Batasan berikut **wajib disclosed** pada Section Diskusi/Keterbatasan di paper.

1. **Cakupan multi-aplikasi.** Knowledge base kini mencakup **8 aplikasi** (Notion, Canva, Word, Excel, Google Drive, Google Docs, Google Slides, Gmail) dengan 85 chunk total. Semua file diindeks ke dalam satu collection ChromaDB, sehingga competition antar aplikasi di dalam top-3 meningkat; performa pada knowledge base yang lebih besar (jumlah aplikasi atau panjang dokumen) belum diuji.
2. **Satu model embedding.** Hanya `paraphrase-multilingual-MiniLM-L12-v2` yang dipakai. Perbandingan antar-model embedding (misalnya `intfloat/multilingual-e5-large`) belum dilakukan.
3. **Tidak ada reranking.** Retrieval memakai hybrid search (vektor + leksikal, `FUSION_ALPHA = 0.5`), tetapi **tanpa tahap rerank**. Chunk yang relevan tapi berada di peringkat 4–5 tetap tidak pernah sampai ke LLM. Pada set 24 pertanyaan uji multi-aplikasi, hybrid search menutup seluruh 24 artikel acuan pada top-3, tetapi 4 dari 24 baru masuk pada top-1 (Top-1 hit rate 0.833). Pada set 15 parafrase single-aplikasi (Section 4.4), 1 dari 15 masih luput ("tombol pintas" vs ARTIKEL 14 "Pintasan Keyboard"). Angka 1.000 pada Section 4.3 jangan diklaim sebagai performa retrieval generality.
4. **Ukuran chunk tetap.** `CHUNK_SIZE = 800` dan `CHUNK_OVERLAP = 100` ditetapkan konstan, tanpa eksperimen sensitivitas. Chunk yang lebih kecil mengurangi konteks; lebih besar menambah token dan latensi.
   - `ponytail:` bila reviewer meminta analisis sensitivitas, jadikan `CHUNK_SIZE`/`CHUNK_OVERLAP` parameter yang di-sweep pada 3–5 nilai dan laporkan kurva trade-off coverage vs latensi.
5. **Bahasa Indonesia saja.** Seluruh dokumen, prompt, dan pertanyaan berbahasa Indonesia. Performa pada bahasa lain tidak terukur; `paraphrase-multilingual-MiniLM-L12-v2` memang mendukung beberapa bahasa, tetapi LLM dan dokumen uji tetap Indonesian.
6. **Tidak ada autentikasi maupun persistensi riwayat.** Sesuai Out-of-Scope PRD: riwayat chat hanya hidup di `st.session_state` selama sesi Streamlit aktif, dan hilang saat tab ditutup. Tidak ada login/register dan tidak ada database relasional.
7. **Ketergantungan pada Google API.** Gemini `gemini-flash-lite-latest` memerlukan `GOOGLE_API_KEY` aktif dan koneksi web yang stabil. Model lama seperti `gemini-2.5-flash` sudah tidak diberikan kepada key baru (balasan 404), karena itu ada daftar fallback dan `GEMINI_MODEL` di `.env` untuk memaksa model tertentu. Free tier punya rate limit, dan volume penuh bisa memunculkan 429. Semua pemanggilan LLM dibungkus `LLMUnavailable` supaya aplikasi tetap jalan (degradasi dengan peringatan) meski API mati.
8. **Tanpa GPU.** Semua embedding berjalan di CPU lewat sentence-transformers; tidak ada kebutuhan GPU (NFR-03 terpenuhi). Konsekuensinya, embedding chunk cukup banyak akan terasa lambat di laptop.
9. **Metrik substitusi.** Sudah dibahas di Section 3.3 — keyword coverage dan refusal rate adalah proxy, bukan penilaian faithfulness oleh manusia.
10. **Penolakan LLM bersifat stokastik.** `temperature=0` tidak menjamin determinisme penuh pada sisi server LLM. Terukur: pertanyaan in-scope Q14 (Google Drive, riwayat versi) ditolak pada 1 dari 4 percobaan sebelum system prompt diperjelas, meski chunk artikel acuannya ada di peringkat 1. Setelah prompt menegaskan "hanya menolak bila konteks benar-benar tidak memuat jawabannya", Q14 dijawab konsisten pada 4 percobaan. Ini alasan system prompt harus ikut direvisi bila metrik penolakan berubah.
11. **Free tier membatasi throughput.** Batas 15 permintaan/menit membuat eval 60 panggilan butuh jeda 4.5 detik (`eval.py --pacing`). Tanpa jeda, 14 dari 60 baris gagal dengan 429. Error 429 dan 503 kini dicoba ulang otomatis dengan backoff yang mengikuti durasi yang diminta API.
12. **Konten panduan ditulis dari pengetahuan produk, bukan dokumentasi resmi.** Nama menu dan label diambil dari versi produk yang umum; build tertentu dapat menamai berbeda. Tidak ada verifikasi otomatis terhadap dokumentasi resmi.

---

## 6. Troubleshooting

| Gejala | Penyebab | Solusi |
| :--- | :--- | :--- |
| Sidebar Streamlit menampilkan "Index kosong" / "Jalankan `python ingest.py`" | Index Chroma belum dibangun, atau `chroma_db/` terhapus | Jalankan `python ingest.py`, atau tekan **Rebuild Index** di sidebar aplikasi |
| `GOOGLE_API_KEY belum dikonfigurasi` saat `python eval.py` | File `.env` belum ada atau kosong | `copy .env.example .env`, isi key, jalankan ulang |
| Peringatan `GOOGLE_API_KEY belum diatur` di UI Streamlit | Key belum dimuat; input pertanyaan otomatis dinonaktifkan | Isi `.env` lalu jalankan ulang aplikasi |
| Gagal download model embedding (`Failed to load ... paraphrase-multilingual-MiniLM-L12-v2`) | Butuh koneksi ke Hugging Face saat model belum ada di cache lokal | Pastikan jaringan aktif, lalu jalankan ulang — model otomatis tersimpan di cache `~/.cache/huggingface`. Pesan symlink di Windows hanya peringatan, abaikan |
| `Port 8501 is already in use` | Streamlit sebelumnya masih berjalan | `streamlit run app.py --server.port 8502`, atau tutup proses Streamlit lama |
| `429` / `RESOURCE_EXHAUSTED` dari Gemini | Rate limit free tier | Tunggu beberapa saat; kurangi jumlah pertanyaan per run; atau pakai key dengan kuota lebih besar |
| `Panggilan LLM gagal` di UI | Key tidak valid / kuota habis / model tidak tersedia untuk key tersebut | Cek pesan error lengkap di `eval_results.csv` atau log; ganti key bila perlu |
| Jumlah chunk berbeda antar dua kali `python ingest.py` | Sumber dokumen berubah (mis. `.txt` diganti `.pdf`) | Itu wajar — jumlah chunk mengikuti isi dokumen. Yang penting collection tidak duplikat |
| `python -c "import guidebot_core"` gagal dengan ModuleNotFoundError | Salah folder | Jalankan dari root proyek, tempat `guidebot_core.py` berada |

---

## 7. Checklist Sebelum Menulis Paper

- [ ] `.env` terisi `GOOGLE_API_KEY` dan **tidak** ter-commit.
- [ ] `python ingest.py` dijalankan; jumlah chunk tercatat dan konsisten.
- [ ] `python eval.py --retrieval-only` dijalankan → `results/retrieval_report.md`.
- [ ] `python eval.py` dijalankan → `results/eval_results.csv` + `results/eval_report.md`; tidak ada baris berawalan `[ERROR]`.
- [ ] Tabel Section 4 terisi dari file keluaran (bukan diketik manual dari ingatan).
- [ ] Metrik dicatat sebagai **proxy berbasis keyword**, mengacu Section 3.3 dan Keterbatasan butir 9.
- [ ] Anotasi manual rubrik 1–5 oleh dua penilai sudah direncanakan untuk skoring kualitatif (langkah lanjutan yang disarankan).
- [ ] Keterbatasan Section 5 dibahas apa adanya di paper.
