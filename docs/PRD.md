# Product Requirements Document (PRD)
## Proyek: GuideBot — Chatbot Asisten Pengguna Berbasis RAG untuk Panduan Dasar `[Nama Aplikasi]`

**Nama Aplikasi:** GuideBot  
**Versi:** 1.2  
**Tujuan:** Tugas Besar Mata Kuliah Kecerdasan Buatan & Bahan Publikasi *Paper* Jurnal  
**Status:** Siap Implementasi  

---

### 1. Latar Belakang & Masalah
Pengguna baru aplikasi produktivitas (`[Nama Aplikasi]`, seperti Canva, Notion, atau Google Drive) sering mengalami kesulitan saat harus mencari langkah-langkah penggunaan fitur dasar secara manual melalui halaman *Help Center* yang panjang dan tersebar. Di sisi lain, penggunaan *Large Language Model* (LLM) secara langsung tanpa referensi dokumen berisiko menghasilkan **halusinasi** (memberikan langkah-langkah yang usang, tidak akurat, atau mengarang nama menu yang tidak ada di aplikasi).

### 2. Tujuan Produk
1. Membangun **GuideBot**, asisten virtual (chatbot) berbasis web yang mampu menjawab pertanyaan seputar panduan dasar `[Nama Aplikasi]` menggunakan arsitektur **Retrieval-Augmented Generation (RAG)**.
2. Memastikan setiap jawaban yang diberikan GuideBot **100% berlandaskan (*grounded*)** pada dokumen panduan resmi yang telah disiapkan.
3. Menghasilkan data evaluasi kuantitatif dan kualitatif yang valid untuk kebutuhan penulisan *paper* jurnal ilmiah (membandingkan performa LLM polos vs GuideBot RAG).

### 3. Target Pengguna
* Pengguna pemula `[Nama Aplikasi]` yang membutuhkan panduan langkah demi langkah (*step-by-step*) secara cepat.
* Dosen pengampu dan *reviewer* tugas besar / jurnal sebagai evaluator sistem GuideBot.

### 4. Ruang Lingkup (*Scope*)
* **In-Scope:**
  * Basis pengetahuan (*knowledge base*) berasal dari **8 aplikasi** (Notion, Canva, Word, Excel, Google Drive, Google Docs, Google Slides, Gmail); masing-masing punya satu file panduan `data/panduan_<slug>.txt` berisi 8–15 artikel panduan dasar resmi.
  * Antarmuka obrolan (*chat interface*) sederhana berbasis web menggunakan `Streamlit` dengan identitas **GuideBot**.
  * Sistem mampu menjawab pertanyaan sesuai konteks dokumen dan menolak/mengakui ketidaktahuan jika pertanyaan berada di luar dokumen (*out-of-scope*).
  * Menampilkan referensi potongan teks (*source chunk*) yang digunakan untuk menjawab pertanyaan.
* **Out-of-Scope:**
  * Integrasi langsung ke akun pengguna `[Nama Aplikasi]` (OAuth/API eksternal).
  * Pemrosesan gambar/*screenshot* (*Multimodal Vision*).
  * Autentikasi pengguna (*login/register*) dan penyimpanan riwayat chat jangka panjang di database relasional.

### 5. Kebutuhan Fungsional (*Functional Requirements*)
| ID | Fitur | Deskripsi | Prioritas |
| :--- | :--- | :--- | :--- |
| **FR-01** | *Document Ingestion* | Sistem mampu membaca file panduan `.pdf` atau `.txt`, memecahnya menjadi potongan teks (*chunking*), membuat *embedding*, dan menyimpannya ke *vector database* lokal. | Tinggi |
| **FR-02** | Antarmuka Chat GuideBot | Pengguna dapat mengetik pertanyaan di kolom *input* dan melihat riwayat percakapan pada sesi aktif. | Tinggi |
| **FR-03** | *Semantic Retrieval* | Sistem mengambil *top-$k$* ($k=3$) potongan dokumen paling relevan berdasarkan *cosine similarity* terhadap pertanyaan pengguna. | Tinggi |
| **FR-04** | *Grounded Generation* | LLM menyusun jawaban bahasa Indonesia yang jelas berdasarkan potongan dokumen yang diambil, dan menjawab *"Maaf, informasi tersebut tidak ditemukan dalam panduan"* jika tidak relevan. | Tinggi |
| **FR-05** | Tampilan Sumber (*Citations*) | Sistem menampilkan *expander* yang berisi potongan teks asli dari dokumen yang menjadi dasar jawaban GuideBot. | Sedang |

### 6. Kebutuhan Non-Fungsional (*Non-Functional Requirements*)
* **NFR-01 (Performa):** Waktu respons (*latency*) dari pertanyaan dikirim hingga jawaban tampil ditargetkan di bawah 5 detik.
* **NFR-02 (Akurasi):** Tingkat *Faithfulness* (kesesuaian jawaban terhadap dokumen) dan *Answer Relevance* minimal $\ge 85\%$ pada pengujian 30 pertanyaan uji.
* **NFR-03 (Kemudahan *Deployment*):** Dapat dijalankan secara lokal di laptop mahasiswa menggunakan Python Virtual Environment (`venv`) tanpa memerlukan GPU khusus.

### 7. Kriteria Keberhasilan (*Success Metrics*)
1. Aplikasi web GuideBot berjalan lancar tanpa *error* saat demo di depan dosen.
2. Tersedia tabel hasil pengujian atas **30 pertanyaan uji** (24 *in-scope* — 3 per aplikasi — dan 6 *out-of-scope*) yang siap dimasukkan ke Bab Hasil & Pembahasan di *paper* jurnal, dilengkapi rincian metrik retrieval per aplikasi.

### 8. Catatan Revisi 1.2

- **Perluasan cakupan**: knowledge base berubah dari satu aplikasi (Notion, 15 artikel) menjadi **8 aplikasi** (Notion, Canva, Word, Excel, Google Drive, Google Docs, Google Slides, Gmail). Satu file panduan per aplikasi: `data/panduan_<slug>.txt` (versi `.pdf` tetap tersedia sebagai turunan).
- **Format heading artikel** menjadi `<LABEL APLIKASI> - ARTIKEL <N> - <JUDUL>` agar tiap chunk membawa identitas aplikasi dan artikelnya; pengindeksan tetap ke dalam satu collection ChromaDB.
- **Evaluasi**: dataset `data/test_questions.json` diperluas menjadi 30 pertanyaan (24 *in-scope*, 3 per aplikasi, dan 6 *out-of-scope*), dengan `topic` berisi heading artikel lengkap.
- **Antarmuka**: sidebar kini menampilkan rincian jumlah chunk per aplikasi, dan tiap sumber jawaban menampilkan nama aplikasi serta judul artikel.