"""Inti RAG GuideBot: ingestion, retrieval, prompt, dan pemanggilan LLM.

Semua dokumen, prompt, dan pesan antarmuka dalam bahasa Indonesia.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

load_dotenv()

DATA_DIR = "data"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "panduan"
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_MODEL = "gemini-flash-lite-latest"
LLM_FALLBACK_MODELS = ("gemini-flash-latest",)
TOP_K = 3

NO_ANSWER_MARKER = "tidak ditemukan dalam"
REFUSAL_TEXT = "Maaf, informasi tersebut tidak ditemukan dalam dokumen panduan yang tersedia."

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
FUSION_ALPHA = 0.5  # bobot skor vektor dalam hybrid search (terukur, Section 4.3)
MAX_LLM_RETRIES = 4  # percobaan ulang saat kena rate limit free tier (429)

SYSTEM_PROMPT = (
    "Anda adalah GuideBot, asisten panduan pengguna yang ramah dan membantu. "
    "Jawablah pertanyaan pengguna HANYA berdasarkan konteks dokumen yang diberikan "
    "di bawah ini. Jangan menggunakan pengetahuan di luar konteks tersebut. "
    "Gunakan potongan konteks yang paling menjawab pertanyaan, dan sebutkan "
    "nama aplikasi serta judul artikel yang dipakai bila relevan. "
    "Hanya jawab dengan jujur bila konteks benar-benar tidak memuat jawabannya: "
    f"'{REFUSAL_TEXT}'\n\n"
    "Konteks:\n{context}\n\n"
    "Pertanyaan: {question}\nJawaban:"
)


class LLMUnavailable(Exception):
    """Dipakai saat LLM tidak bisa dipakai (API key kosong atau panggilan gagal)."""


class LocalEmbeddings(Embeddings):
    """Embedding lokal dengan sentence-transformers (tanpa API key)."""

    _cache: dict[str, "SentenceTransformer"] = {}

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.model_name = model_name

    def _load(self):
        if self.model_name not in LocalEmbeddings._cache:
            from sentence_transformers import SentenceTransformer

            LocalEmbeddings._cache[self.model_name] = SentenceTransformer(self.model_name)
        return LocalEmbeddings._cache[self.model_name]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._load().encode(
            list(texts), normalize_embeddings=True, show_progress_bar=False
        )
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


# --- Pemuatan dokumen (TXT / PDF) ---------------------------------------------


def _load_pdf(path: Path) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    docs = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(
                Document(page_content=text, metadata={"source": str(path), "page": number})
            )
    return docs


def _load_txt(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8").strip()
    return [Document(page_content=text, metadata={"source": str(path), "page": None})]


def load_documents(file_path: str | Path) -> list[Document]:
    """Baca file panduan (.txt atau .pdf) menjadi list Document."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File panduan tidak ditemukan: {path}")
    if path.suffix.lower() == ".pdf":
        return _load_pdf(path)
    return _load_txt(path)


def default_sources() -> list[Path]:
    """Seluruh file panduan multi-aplikasi di data/: data/panduan_<slug>.txt.

    Satu file per aplikasi; semua file diindeks ke dalam satu collection Chroma.
    """
    data_dir = Path(DATA_DIR)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Folder data tidak ditemukan: {DATA_DIR}")
    sources = sorted(data_dir.glob("panduan_*.txt"))
    if not sources:
        raise FileNotFoundError(f"Tidak ada file panduan_*.txt di folder {DATA_DIR}")
    return sources


def _app_label_from_path(path: Path) -> str:
    """Label aplikasi turunan dari nama file: panduan_google_drive.txt -> GOOGLE DRIVE."""
    slug = path.stem[len("panduan_"):] if path.stem.startswith("panduan_") else path.stem
    return slug.replace("_", " ").replace("-", " ").upper().strip()


# --- Chunking (pembatas karakter, potong antar paragraf lebih dulu) --------

# Heading artikel multi-aplikasi: "<APP LABEL> - ARTIKEL <N> - <JUDUL>"
APP_HEADING_RE = re.compile(
    r"^(?P<app>[A-Z][A-Z ]*?)\s*-\s*ARTIKEL\s+(?P<number>\d+)\s*-\s*(?P<title>[^\n]+)$",
    re.MULTILINE,
)


def split_sections(text: str) -> list[tuple[str, str, str]]:
    """Pecah teks menjadi (app, judul artikel, isi) per bagian berheading.

    Heading yang dikenali: "<APP LABEL> - ARTIKEL <N> - <JUDUL>", misalnya
    "CANVA - ARTIKEL 3 - MENGUBAH UKURAN DESAIN". Baris sebelum heading pertama
    (mis. judul dokumen) diabaikan untuk pemecahan chunk.
    """
    matches = list(APP_HEADING_RE.finditer(text))
    if not matches:
        return []
    sections: list[tuple[str, str, str]] = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        app = match.group("app").strip()
        article = f"ARTIKEL {match.group('number')} - {match.group('title').strip()}"
        sections.append((app, article, body))
    return sections


def _parse_chunk_header(text: str) -> tuple[str, str]:
    """Ambil (app, artikel) dari baris pertama sebuah chunk."""
    first_line = text.split("\n", 1)[0]
    match = APP_HEADING_RE.match(first_line)
    if not match:
        return "", ""
    app = match.group("app").strip()
    article = f"ARTIKEL {match.group('number')} - {match.group('title').strip()}"
    return app, article


def _sentence_blocks(paragraph: str, chunk_size: int) -> list[str]:
    """Pecah paragraf panjang menjadi blok kalimat di bawah batas ukuran."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?:])\s+", paragraph) if s.strip()]
    blocks: list[str] = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip() if current else sentence
        if not current or len(candidate) <= chunk_size:
            current = candidate
        else:
            blocks.append(current)
            current = sentence
    if current:
        blocks.append(current)
    return blocks


def _tail(text: str, size: int) -> str:
    """Ambil ekor teks sepanjang +/- size, dipotong pada batas kata."""
    if size <= 0 or not text:
        return ""
    tail = text[-size:]
    space = tail.find(" ")
    if 0 <= space < len(tail) - 1:
        tail = tail[space + 1 :]
    return tail.strip()


def chunk_text(
    text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """Pemecah teks: paragraf dulu, baru kalimat; tanpa memotong di tengah kalimat.

    Bila teks memuat heading "ARTIKEL N - ...", tiap bagian dipisah lebih dulu
    sehingga judul selalu menyatu dengan isinya.
    """
    sections = split_sections(text)
    if sections:
        chunks: list[str] = []
        for app, article, body in sections:
            header = f"{app} - {article}"
            for part in _split_body(body, chunk_size, chunk_overlap):
                chunks.append(f"{header}\n{part}" if part else header)
        return chunks
    return _split_body(text, chunk_size, chunk_overlap)


def _split_body(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Pecah isi menjadi potongan <= chunk_size; dipotong antar paragraf/kalimat."""
    blocks: list[str] = []
    for raw in re.split(r"\n\s*\n", text):
        paragraph = raw.strip()
        if not paragraph:
            continue
        if len(paragraph) <= chunk_size:
            blocks.append(paragraph)
            continue
        for block in _sentence_blocks(paragraph, chunk_size):
            if len(block) <= chunk_size:
                blocks.append(block)
            else:  # kalimat tunggal yang sangat panjang
                blocks.extend(
                    block[i : i + chunk_size]
                    for i in range(0, len(block), chunk_size)
                )

    chunks: list[str] = []
    current = ""
    for block in blocks:
        candidate = f"{current}\n\n{block}" if current else block
        if not current or len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current)
            ekor = _tail(current, chunk_overlap)
            current = f"{ekor}\n\n{block}" if ekor else block
    if current.strip():
        chunks.append(current)
    return chunks


# --- Vector store ------------------------------------------------------------


def build_vectorstore():
    """Chroma persisten di CHROMA_DIR dengan embedding lokal."""
    from langchain_chroma import Chroma

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=LocalEmbeddings(),
        persist_directory=CHROMA_DIR,
    )


def index_size() -> int:
    """Jumlah chunk yang tersimpan di index (0 bila index belum ada)."""
    try:
        import chromadb

        client = chromadb.PersistentClient(path=CHROMA_DIR)
        return client.get_collection(COLLECTION_NAME).count()
    except Exception:
        return 0


def index_summary() -> dict[str, int]:
    """Jumlah chunk per aplikasi label, dibaca dari metadata collection.

    Mengembalikan {} bila index belum ada, kosong, atau tidak bisa dibaca.
    """
    try:
        import chromadb

        client = chromadb.PersistentClient(path=CHROMA_DIR)
        collection = client.get_collection(COLLECTION_NAME)
        metadatas = collection.get(include=["metadatas"]).get("metadatas") or []
    except Exception:
        return {}
    counts: dict[str, int] = {}
    for meta in metadatas:
        app = (meta or {}).get("app") or "-"
        counts[app] = counts.get(app, 0) + 1
    return counts


STOP_WORDS = {
    "yang", "untuk", "dengan", "dari", "pada", "cara", "bagaimana", "apa",
    "dan", "atau", "ini", "itu", "adalah", "bisa", "saya", "gimana",
    "di", "ke", "sebagai", "oleh", "akan", "tidak", "juga", "sudah",
}

# Peningkatan retrieval berbasis label aplikasi (lihat IMPLEMENTATION_GUIDE Section 4).
# Bobot kecil: label aplikasi yang disebut pertanyaan diberi bonus kecil pada skor
# hybrid, dan ikut ditambahkan ke teks query embedding (bukan ke query asli).
APP_LABEL_BOOST = 0.15
USE_APP_LABEL = True


def _tokens(text: str) -> set[str]:
    """Kata kunci unik untuk pencocokan leksikal."""
    return {
        word
        for word in re.findall(r"[a-z0-9]+", text.lower())
        if word not in STOP_WORDS and len(word) > 2
    }


_ALIAS_CACHE: dict[str, str] | None = None
# Suku kata terakhir yang terlalu umum untuk dijadikan alias aplikasi.
GENERIC_ALIASES = {"word", "drive", "docs", "form", "note", "sheet"}


def _app_aliases() -> dict[str, str]:
    """Alias nama aplikasi -> label aplikasi, dibaca dari data/panduan_*.txt.

    Alias: label penuh ("google drive"), label tanpa spasi ("googledrive"), dan
    untuk label multi-kata juga suku kata terakhir ("drive"). Hasil di-cache
    karena dipanggil pada setiap retrieval.
    """
    global _ALIAS_CACHE
    if _ALIAS_CACHE is None:
        aliases: dict[str, str] = {}
        try:
            sources = default_sources()
        except FileNotFoundError:
            sources = []
        for path in sources:
            label = _app_label_from_path(path)
            if not label:
                continue
            base = label.lower()
            if base in GENERIC_ALIASES:
                continue  # "word"/"docs" terlalu sering muncul sebagai kata umum
            aliases[base] = label
            aliases[base.replace(" ", "")] = label
            if " " in base:
                last = base.split(" ")[-1]
                if last not in GENERIC_ALIASES:
                    aliases[last] = label
        _ALIAS_CACHE = aliases
    return _ALIAS_CACHE


def detect_app_label(question: str) -> str:
    """Label aplikasi yang disebut pertanyaan (mis. "GOOGLE SLIDES"), atau "".

    Kecocokan dibatasi batas kata alfanumerik supaya "meet" tidak cocok dengan
    "meeting" dan "zoom" tidak cocok dengan "zooming".
    """
    text = question.lower()
    best: tuple[str, str] = ("", "")
    for alias, label in _app_aliases().items():
        pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
        if re.search(pattern, text) and len(alias) > len(best[0]):
            best = (alias, label)
    return best[1]


def retrieve(
    question: str, k: int = TOP_K, apps: list[str] | None = None
) -> list[Document]:
    """Ambil k chunk terbaik untuk pertanyaan.

    Hybrid search: skor cosine digabung dengan skor leksikal (tumpang tindih
    kata kunci ternormalisasi). Nilai FUSION_ALPHA=0.5 dipilih dari pengukuran
    pada 24 pertanyaan uji multi-aplikasi + 15 pertanyaan parafrase (lihat
    IMPLEMENTATION_GUIDE.md Section 4.3).

    Peningkatan label aplikasi (opsional, `USE_APP_LABEL`): bila pertanyaan
    menyebut nama aplikasi, label itu ditambahkan ke teks query embedding dan
    chunk dari aplikasi tersebut mendapat bonus kecil pada skor hybrid.
    `apps` membatasi sumber ke beberapa aplikasi (filter sidebar).
    """
    store = build_vectorstore()
    label = detect_app_label(question) if USE_APP_LABEL else ""
    query_text = f"{label} {question}".strip() if label else question
    hits = store.similarity_search_with_score(query_text, k=max(k * 5, 25))
    if not hits:
        return []

    wanted = {a.upper() for a in apps} if apps else None
    query_words = _tokens(question)
    scored: list[tuple[float, Document]] = []
    for doc, distance in hits:
        doc_app = (doc.metadata.get("app") or "").upper()
        if wanted is not None and doc_app not in wanted:
            continue
        vector_score = 1.0 - float(distance)
        lexical_score = len(query_words & _tokens(doc.page_content)) / max(
            1, len(query_words)
        )
        score = FUSION_ALPHA * vector_score + (1 - FUSION_ALPHA) * lexical_score
        if label and doc_app == label.upper():
            score += APP_LABEL_BOOST
        scored.append((score, doc))
    scored.sort(key=lambda item: -item[0])
    return [doc for _, doc in scored[:k]]


def build_prompt(question: str, docs: list[Document]) -> str:
    """Susun prompt: system prompt + konteks berlabel sumber + pertanyaan."""
    blocks = []
    for number, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "-")
        page = doc.metadata.get("page")
        app = doc.metadata.get("app") or ""
        article = doc.metadata.get("article") or ""
        label = f"{app} — {article}" if app and article else str(source)
        label = f"{label} ({source})"
        if page:
            label = f"{label} hal. {page}"
        blocks.append(f"[Potongan {number}] Sumber: {label}\n{doc.page_content}")
    context = "\n\n".join(blocks)
    return SYSTEM_PROMPT.format(context=context, question=question)


# --- LLM ---------------------------------------------------------------------


def llm_available() -> bool:
    """True bila GOOGLE_API_KEY tersedia di environment."""
    return bool((os.getenv("GOOGLE_API_KEY") or "").strip())


def llm_model_candidates() -> list[str]:
    """Model yang dicoba berurutan; yang pertama yang tersedia dipakai."""
    configured = (os.getenv("GEMINI_MODEL") or "").strip()
    models = [configured] if configured else []
    for name in (LLM_MODEL, *LLM_FALLBACK_MODELS):
        if name not in models:
            models.append(name)
    return models


def get_llm():
    """Buat ChatGoogleGenerativeAI; lempar LLMUnavailable bila tidak bisa.

    Model diambil dari env GEMINI_MODEL bila diisi, jika tidak dicoba daftar
    LLM_MODEL lalu fallback. Retry bawaan dinonaktifkan supaya kegagalan
    model (404/429) muncul cepat tanpa menunggu puluhan detik.
    """
    api_key = (os.getenv("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise LLMUnavailable(
            "GOOGLE_API_KEY belum diatur. Isi file .env lalu jalankan ulang aplikasi."
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    errors: list[str] = []
    for model in llm_model_candidates():
        try:
            return ChatGoogleGenerativeAI(
                model=model,
                temperature=0,
                google_api_key=api_key,
                max_retries=0,
            )
        except Exception as exc:  # konfigurasi/paket bermasalah
            errors.append(f"{model}: {exc}")
    raise LLMUnavailable("Gagal menyiapkan LLM: " + " | ".join(errors))


def _is_model_unavailable(exc: Exception) -> bool:
    """True bila error berarti model tidak tersedia (404) untuk key ini."""
    text = str(exc).upper()
    return "404" in text or "NOT_FOUND" in text or "NO LONGER AVAILABLE" in text


def _invoke_once(llm, prompt: str) -> str:
    response = llm.invoke(prompt)
    content = getattr(response, "content", response)
    if isinstance(content, list):  # Gemini bisa mengembalikan daftar part
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)


def _retry_delay(exc: Exception, attempt: int) -> float:
    """Tunggu berapa lama sebelum mencoba lagi: patuhi durasi dari API bila ada."""
    match = re.search(r"retry in ([0-9.]+)s", str(exc))
    if match:
        return min(float(match.group(1)) + 1.0, 70.0)
    return min(2.0 * (2**attempt), 60.0)


def _is_quota_error(exc: Exception) -> bool:
    """True bila error sementara yang layak dicoba ulang.

    429 = kuota free tier habis, 503 = model sedang terbebani. Keduanya
    bersifat sementara; tanpa retry satu baris eval gagal dan angka paper
    jadi tidak lengkap.
    """
    text = str(exc).upper()
    return (
        "429" in text
        or "RESOURCE_EXHAUSTED" in text
        or "QUOTA" in text
        or "503" in text
        or "UNAVAILABLE" in text
    )


def _invoke(llm, prompt: str) -> str:
    """Panggil LLM; fallback model bila model tak tersedia, retry bila kuota habis.

    Dua kegagalan nyata ditangani di sini:
    - 404 model tidak tersedia untuk key ini -> pindah ke model fallback.
    - 429 free tier (batas per menit) -> tunggu sesuai durasi yang diminta API,
      lalu coba lagi. Tanpa retry, satu eval penuh gagal sebagian besar.
    """
    from langchain_google_genai import ChatGoogleGenerativeAI

    candidates = llm_model_candidates()
    current = llm
    errors: list[str] = []
    for index, model in enumerate(candidates):
        if index > 0:
            if current is not None and getattr(current, "model", None) == model:
                continue
            try:
                current = ChatGoogleGenerativeAI(
                    model=model,
                    temperature=0,
                    google_api_key=(os.getenv("GOOGLE_API_KEY") or "").strip(),
                    max_retries=0,
                )
            except Exception as exc:
                errors.append(f"{model}: {exc}")
                continue
        for attempt in range(MAX_LLM_RETRIES + 1):
            try:
                return _invoke_once(current, prompt)
            except Exception as exc:
                errors.append(f"{model}: {exc}")
                if _is_model_unavailable(exc):
                    break  # pindah ke model fallback berikutnya
                if _is_quota_error(exc) and attempt < MAX_LLM_RETRIES:
                    time.sleep(_retry_delay(exc, attempt))
                    continue
                raise LLMUnavailable("Panggilan LLM gagal: " + " | ".join(errors[-1:]))
    raise LLMUnavailable("Panggilan LLM gagal: " + " | ".join(errors))


def answer(
    question: str, k: int = TOP_K, apps: list[str] | None = None
) -> dict:
    """Jawab pertanyaan berbasis dokumen; hasilnya memuat sumber & status penolakan."""
    docs = retrieve(question, k=k, apps=apps)
    if not docs:
        return {"answer": REFUSAL_TEXT, "sources": [], "refused": True}
    text = _invoke(get_llm(), build_prompt(question, docs))
    sources = [
        {
            "text": doc.page_content,
            "source": doc.metadata.get("source", "-"),
            "page": doc.metadata.get("page"),
            "app": doc.metadata.get("app", ""),
            "article": doc.metadata.get("article", ""),
        }
        for doc in docs
    ]
    return {
        "answer": text,
        "sources": sources,
        "refused": NO_ANSWER_MARKER in text.lower(),
    }


def llm_only_answer(question: str) -> str:
    """Baseline LLM polos: tanpa konteks dokumen sama sekali."""
    return _invoke(get_llm(), f"Pertanyaan: {question}\nJawaban:")


# --- Ingestion ----------------------------------------------------------------


def ingest(file_path: str | None = None) -> dict:
    """Bangun ulang index Chroma dari file panduan (wipe + create, bukan append).

    Tanpa argumen: semua file data/panduan_*.txt diindeks (multi-aplikasi).
    Dengan argumen: hanya file tersebut.
    """
    paths = [Path(file_path)] if file_path else default_sources()

    chunks: list[Document] = []
    per_app: dict[str, int] = {}
    for path in paths:
        fallback_app = _app_label_from_path(path)
        counter = 0
        for doc in load_documents(path):
            source = Path(doc.metadata.get("source", str(path))).as_posix()
            for text in chunk_text(doc.page_content):
                app, article = _parse_chunk_header(text)
                if not app:
                    app = fallback_app
                counter += 1
                metadata = {
                    "source": source,
                    "app": app,
                    "article": article,
                    "page": doc.metadata.get("page"),
                    "chunk": counter,
                }
                chunks.append(Document(page_content=text, metadata=metadata))
                per_app[app] = per_app.get(app, 0) + 1

    import chromadb

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # collection belum pernah dibuat

    build_vectorstore().add_documents(chunks)
    return {
        "documents": len(chunks),
        "source": str(paths[0]),
        "sources": [str(p) for p in paths],
        "per_app": per_app,
    }
