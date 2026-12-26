# Arsitektur Sistem GuideBot (Chatbot RAG)
## Panduan Dasar `[Nama Aplikasi]`

Dokumen ini menjelaskan desain teknis, alur data, dan tumpukan teknologi (*tech stack*) yang digunakan untuk membangun **GuideBot** secara sederhana, ringan, dan mudah direproduksi.

---

### 1. Tumpukan Teknologi (*Tech Stack*)
| Komponen | Teknologi / Library | Alasan Pemilihan |
| :--- | :--- | :--- |
| **Bahasa Pemrograman** | Python 3.10+ | Standar industri untuk AI/ML dan ekosistem melimpah. |
| **Frontend / UI** | `Streamlit` | Sangat cepat untuk membuat antarmuka chat interaktif **GuideBot** hanya dalam satu file Python. |
| **Framework RAG** | `LangChain` | Memudahkan orkestrasi *loader*, *text splitter*, *vector store*, dan *prompt template*. |
| **Model LLM** | Google Gemini API (`gemini-flash-lite-latest`, fallback `gemini-flash-latest`) via `langchain-google-genai` | Cepat, akurat dalam bahasa Indonesia, dan tersedia *free tier* API Key. |
| **Model Embedding** | Google Generative AI Embeddings / `sentence-transformers` | Mengubah teks menjadi vektor numerik dengan kualitas semantik tinggi. |
| **Vector Database** | `ChromaDB` (`langchain-chroma`) | Ringan, *open-source*, mendukung penyimpanan persisten lokal, dan sangat mudah diintegrasikan dengan LangChain. |
| **Document Loader** | `pypdf` (`PyPDFLoader`) / `TextLoader` | Ringan dan stabil untuk membaca teks bersih dari PDF/TXT. |

---

### 2. Diagram Arsitektur Alur Data

Sistem **GuideBot** terbagi menjadi dua fase utama: **Fase Ingestion (Offline/Inisialisasi)** dan **Fase Retrieval & Generation (Online/Saat Pengguna Bertanya)**.

```text
========================================================================
FASE 1: INGESTION (Pemrosesan Knowledge Base)
========================================================================
[File Panduan per Aplikasi (data/panduan_<slug>.txt, 8 file)]
          │
          ▼
  (Document Loader)         --> Ekstraksi teks mentah (multi-file)
          │
          ▼
  (Text Splitter per Artikel) --> split_sections() pada heading
                                "<APP> - ARTIKEL N - JUDUL";
                                chunk_size = 500-800, chunk_overlap = 100
          │
          ▼
  (Embedding Model)         --> Konversi teks ke vektor numerik
          │
          ▼
  [(ChromaDB Vector Store)] --> Disimpan lokal di folder `chroma_db/`


========================================================================
FASE 2: RETRIEVAL & GENERATION (Saat Pengguna Mengirim Pertanyaan)
========================================================================
[Pertanyaan Pengguna] ──► (Streamlit UI - GuideBot)
          │
          ▼
  (Embedding Model)         --> Konversi pertanyaan ke vektor
          │
          ▼
  [(ChromaDB Vector Store)] --> Similarity Search (Top-k = 3 chunks)
          │
          ▼
  [Potongan Dokumen Relevan] + [Pertanyaan] + [System Prompt Ketat]
          │
          ▼
  (LLM: Gemini API)         --> Menyusun jawaban hanya dari konteks
          │
          ▼
  (Streamlit UI - GuideBot) --> Tampilkan Jawaban + Sumber Potongan Teks
```

---

### 3. Struktur Direktori Proyek
Struktur folder ini dirancang agar rapi dan mudah dikelola di VS Code:

```text
guidebot-rag/
├── data/
│   ├── panduan_notion.txt       # Panduan per aplikasi (satu file per aplikasi, .txt)
│   ├── panduan_notion.pdf       # Versi PDF dari isi yang sama (dibuat make_pdf.py)
│   ├── ... (8 aplikasi: notion, canva, word, excel, google_drive,
│   │         google_docs, google_slides, gmail)
│   └── test_questions.json      # Dataset evaluasi (30 pertanyaan)
├── chroma_db/                   # Folder otomatis penyimpanan persisten ChromaDB
├── .env                         # Menyimpan GOOGLE_API_KEY (jangan di-push ke GitHub)
├── .gitignore                   # Mengabaikan .env, venv/, dan __pycache__/
├── requirements.txt             # Daftar library Python
├── ingest.py                    # Skrip untuk memproses semua file panduan ke ChromaDB
├── make_pdf.py                  # Skrip pembuat PDF per aplikasi
├── app.py                       # Aplikasi utama Streamlit (UI GuideBot + RAG Chain)
├── PRD.md                       # Dokumen PRD GuideBot
├── ARCHITECTURE.md              # Dokumen Arsitektur GuideBot
└── IMPLEMENTATION_GUIDE.md      # Panduan eksekusi & evaluasi jurnal
```

**Ingestion multi-file.** Semua file `data/panduan_<slug>.txt` diindeks ke dalam **satu** collection ChromaDB (`panduan`). Tiap chunk membawa metadata: `source` (file asal), `app` (label aplikasi, mis. `GOOGLE DRIVE`), `article` (mis. `ARTIKEL 3 - MENGUBAH UKURAN DESAIN`), `page` (`None` untuk `.txt`), dan `chunk` (urutan dalam filenya). Jumlah chunk per aplikasi dibaca dari metadata collection lewat `index_summary()`.

**Format heading artikel.** Setiap artikel pada file panduan diawali baris heading di awal baris:

```text
<LABEL APLIKASI> - ARTIKEL <N> - <JUDUL>
```

contoh `CANVA - ARTIKEL 3 - MENGUBAH UKURAN DESAIN`. `split_sections()` memparsing pola ini; baris preamble (judul dokumen) sebelum heading pertama diabaikan untuk pemecahan chunk. Teks chunk selalu diawali heading lengkap `<APP> - <ARTIKEL N - JUDUL>`, sehingga retrieval dapat membedakan aplikasi dan artikel asal.

---

### 4. Desain *System Prompt* (Pencegahan Halusinasi)
Agar **GuideBot** patuh pada dokumen dan tidak mengarang jawaban, *prompt template* yang digunakan adalah:

> *"Anda adalah **GuideBot**, asisten panduan pengguna yang ramah dan membantu. Jawablah pertanyaan pengguna HANYA berdasarkan konteks dokumen yang diberikan di bawah ini. Jangan menggunakan pengetahuan di luar konteks tersebut. Jika informasi yang ditanyakan tidak ada di dalam konteks, jawab dengan jujur: 'Maaf, informasi tersebut tidak ditemukan dalam dokumen panduan yang tersedia.'*  
>  
> *Konteks:*  
> `{context}`  
>  
> *Pertanyaan: {question}  
> Jawaban:"*