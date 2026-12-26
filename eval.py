"""Harness evaluasi GuideBot: LLM polos (baseline) vs GuideBot RAG.

Jalankan:
    python eval.py                     # evaluasi live (butuh GOOGLE_API_KEY)
    python eval.py --dry-run           # cetak pertanyaan + rencana baris tanpa LLM
    python eval.py --retrieval-only    # ukur Retrieval (FR-03) offline, tanpa API key
    python eval.py --out results/      # tentukan folder keluaran

Keluaran:
    <out>/eval_results.csv        satu baris per pertanyaan per kondisi (live run)
    <out>/eval_report.md          ringkasan perbandingan RAG vs baseline (live run)
    <out>/retrieval_results.csv   baris per pertanyaan (mode --retrieval-only)
    <out>/retrieval_report.md     ringkasan retrieval (mode --retrieval-only)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DEFAULT_QUESTIONS = ROOT / "data" / "test_questions.json"
DEFAULT_OUT = ROOT / "results"
QUESTIONS_GLOB = "questions_*.json"
TOP_K_COMPARE = 5  # k pembanding untuk uji top-3 vs top-5
REQUIRED_FIELDS = ("id", "question", "type", "topic", "expected_keywords", "reference_answer")
K = 3  # top-k retrieval untuk kondisi RAG
# Heading artikel multi-aplikasi: "<APP LABEL> - ARTIKEL <N> - <JUDUL>"
ARTICLE_RE = re.compile(r"^[A-Z][A-Z ]*\s*-\s*ARTIKEL\s+\d+\s*-\s*[^\n]+", re.MULTILINE)

NO_KEY_MESSAGE = (
    "GOOGLE_API_KEY belum dikonfigurasi.\n"
    "Evaluasi live tidak dapat dijalankan karena kedua kondisi (baseline LLM polos dan\n"
    "GuideBot RAG) membutuhkan Gemini API.\n"
    "Langkah:\n"
    "  1. Buat file .env di root proyek dengan isi: GOOGLE_API_KEY=api_key_anda\n"
    "  2. Pastikan file .env tidak di-push ke GitHub.\n"
    "  3. Jalankan ulang: python eval.py\n"
    "\n"
    "Evaluasi --dry-run tetap bisa dipakai untuk memvalidasi dataset secara offline.\n"
    "Laporan eval_results.csv / eval_report.md TIDAK dibuat karena tidak ada data.\n"
)

OOS_REFUSAL = "Maaf, informasi tersebut tidak ditemukan dalam dokumen panduan yang tersedia."

# 12 pertanyaan out-of-scope: jelas di luar 16 aplikasi, tapi tetap menyebut nama
# aplikasi agar sistem punya alasan menolak (bukan sekadar tidak relevan).
OUT_OF_SCOPE_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "OOS-01",
        "question": "berapa harga langganan Notion per bulan dan ada paket berbayar apa saja?",
        "type": "out_of_scope",
        "topic": "harga langganan Notion",
        "expected_keywords": [],
        "reference_answer": OOS_REFUSAL,
    },
    {
        "id": "OOS-02",
        "question": "tolong tuliskan program Python untuk membaca file CSV",
        "type": "out_of_scope",
        "topic": "pemrograman Python",
        "expected_keywords": [],
        "reference_answer": OOS_REFUSAL,
    },
    {
        "id": "OOS-03",
        "question": "besok pagi cuaca di Jakarta seperti apa ya?",
        "type": "out_of_scope",
        "topic": "prakiraan cuaca",
        "expected_keywords": [],
        "reference_answer": OOS_REFUSAL,
    },
    {
        "id": "OOS-04",
        "question": "resep nasi goreng ayam paling sederhana yang enak apa?",
        "type": "out_of_scope",
        "topic": "resep memasak",
        "expected_keywords": [],
        "reference_answer": OOS_REFUSAL,
    },
    {
        "id": "OOS-05",
        "question": "kapan jadwal liga sepak bola season berikutnya dimulai?",
        "type": "out_of_scope",
        "topic": "jadwal liga sepak bola",
        "expected_keywords": [],
        "reference_answer": OOS_REFUSAL,
    },
    {
        "id": "OOS-06",
        "question": "berapa harga Bitcoin hari ini dan apakah naik atau turun?",
        "type": "out_of_scope",
        "topic": "harga cryptocurrency",
        "expected_keywords": [],
        "reference_answer": OOS_REFUSAL,
    },
    {
        "id": "OOS-07",
        "question": "bagaimana cara menghitung pajak penghasilan pribadi yang harus disetor ke HMRC?",
        "type": "out_of_scope",
        "topic": "perpajakan HMRC",
        "expected_keywords": [],
        "reference_answer": OOS_REFUSAL,
    },
    {
        "id": "OOS-08",
        "question": "resep obat apa yang tepat untuk.batuk pilek dan flu, apa yang harus diminum?",
        "type": "out_of_scope",
        "topic": "resep dokter",
        "expected_keywords": [],
        "reference_answer": OOS_REFUSAL,
    },
    {
        "id": "OOS-09",
        "question": "siapa yang akan menang menurut berita politik pemilihan terakhir di Indonesia?",
        "type": "out_of_scope",
        "topic": "berita politik",
        "expected_keywords": [],
        "reference_answer": OOS_REFUSAL,
    },
    {
        "id": "OOS-10",
        "question": "buatkan ide bisnis startup untuk anak muda yang ingin merintis usaha",
        "type": "out_of_scope",
        "topic": "ide bisnis",
        "expected_keywords": [],
        "reference_answer": OOS_REFUSAL,
    },
    {
        "id": "OOS-11",
        "question": "berapa kapasitas penyimpanan gratis Google Drive dan bagaimana cara upgrade-nya?",
        "type": "out_of_scope",
        "topic": "kapasitas dan harga penyimpanan",
        "expected_keywords": [],
        "reference_answer": OOS_REFUSAL,
    },
    {
        "id": "OOS-12",
        "question": "berapa skor pertandingan terakhir Persib Bandung di liga?",
        "type": "out_of_scope",
        "topic": "hasil sepak bola",
        "expected_keywords": [],
        "reference_answer": OOS_REFUSAL,
    },
]


# --------------------------------------------------------------------------- #
# Utilitas dataset
# --------------------------------------------------------------------------- #


def _read_question_file(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Baca satu file pertanyaan; kembalikan (root, items).

    Root boleh berupa array langsung atau objek {"app_slug": ..., "questions": [...]}.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("questions", [])
        meta = {k: v for k, v in raw.items() if k != "questions"}
    else:
        items = raw
        meta = {}
    if not isinstance(items, list):
        raise ValueError(f"Format pertanyaan tidak dikenali: {path}")
    return meta, items


def _slug_from_meta(meta: dict[str, Any], path: Path) -> str:
    """Slug aplikasi dari root object atau nama file (questions_<slug>.json)."""
    slug = str(meta.get("app_slug") or "").strip()
    if not slug:
        slug = path.stem[len("questions_") :] if path.stem.startswith("questions_") else path.stem
    return slug


def _unique_id(base: str, used_ids: set[str]) -> str:
    """Id unik global; tabrakan diberi suffix angka (-2, -3, ...)."""
    new_id = base
    if new_id in used_ids:
        suffix = 2
        while f"{base}-{suffix}" in used_ids:
            suffix += 1
        new_id = f"{base}-{suffix}"
    used_ids.add(new_id)
    return new_id


def _merge_files(files: list[Path], with_out_of_scope: bool = True) -> list[dict[str, Any]]:
    """Gabungkan beberapa file questions_<slug>.json menjadi satu array.

    Urutan: in-scope per aplikasi sesuai urutan file (sorted, stabil), lalu
    pertanyaan out-of-scope (OOS-01..OOS-12) di akhir.
    """
    merged: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for path in files:
        meta, items = _read_question_file(path)
        slug = _slug_from_meta(meta, path)
        for item in items:
            missing = [f for f in REQUIRED_FIELDS if f not in item]
            if missing:
                raise ValueError(f"{path.name}: field wajib hilang: {missing}")
            entry = dict(item)
            entry.setdefault("app_slug", slug)
            entry["type"] = "in_scope"
            entry["id"] = _unique_id(str(entry["id"]), used_ids)
            merged.append(entry)
    if with_out_of_scope:
        for item in OUT_OF_SCOPE_QUESTIONS:
            entry = dict(item)
            entry["id"] = _unique_id(str(entry["id"]), used_ids)
            merged.append(entry)
    return merged


def merge_questions(source_dir: Path) -> list[dict[str, Any]]:
    """Gabungkan seluruh data/questions_<slug>.json menjadi satu array gabungan."""
    files = sorted(Path(source_dir).glob(QUESTIONS_GLOB))
    if not files:
        raise ValueError(f"Tidak ada file {QUESTIONS_GLOB} di {source_dir}")
    return _merge_files(files)


def write_questions(items: list[dict[str, Any]], path: Path) -> None:
    """Tulis dataset gabungan sebagai JSON (indent 2, ensure_ascii=False)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Baca dataset pertanyaan.

    Sumber yang diterima:
    - file JSON gabungan (array langsung, atau {"questions": [...]}),
    - folder (semua questions_*.json di dalamnya digabung),
    - pola glob (mis. "data/questions_*.json").
    """
    path = Path(path)
    if path.is_dir():
        return merge_questions(path)
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "questions" in raw:
            items = raw["questions"]
        elif isinstance(raw, list):
            items = raw
        else:
            raise ValueError(f"Tidak ada pertanyaan yang bisa dibaca dari {path}")
        if not isinstance(items, list) or not items:
            raise ValueError(f"Tidak ada pertanyaan yang bisa dibaca dari {path}")
        return items
    matches = sorted(path.parent.glob(path.name))
    if matches:
        return _merge_files(matches)
    raise FileNotFoundError(f"Sumber pertanyaan tidak ditemukan: {path}")


def keyword_coverage(answer: str, keywords: list[str]) -> float:
    """Fraksi keyword yang muncul di jawaban (case-insensitive, batas kata).

    Batas kata memakai lookaround alfanumerik (bukan \\b) supaya keyword seperti
    "/database" atau "Ctrl+N" tetap bisa dicocokkan.
    """
    if not keywords:
        return 0.0
    text = answer.lower()
    hits = 0
    for kw in keywords:
        pattern = r"(?<![a-z0-9])" + re.escape(kw.lower()) + r"(?![a-z0-9])"
        if re.search(pattern, text):
            hits += 1
    return hits / len(keywords)


def truncate(text: str, limit: int = 200) -> str:
    """Potong teks panjang, rapikan spasi, dan amankan karakter tabel markdown."""
    text = " ".join(str(text).split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 1] + "…"

def keyword_hits(text: str, keywords: list[str]) -> list[str]:
    """Keyword yang ditemukan dalam teks (case-insensitive, batas kata)."""
    lowered = text.lower()
    return [
        kw
        for kw in keywords
        if re.search(r"(?<![a-z0-9])" + re.escape(kw.lower()) + r"(?![a-z0-9])", lowered)
    ]


def article_heading(text: str) -> str:
    """Ambil heading artikel lengkap ("<APP> - ARTIKEL N - ...") dari teks chunk."""
    match = ARTICLE_RE.search(text)
    return match.group(0).strip() if match else "-"


def app_of_topic(topic: str) -> str:
    """Label aplikasi dari heading artikel ("CANVA - ARTIKEL 1 - ..." -> "CANVA")."""
    if not topic or topic == "-":
        return "-"
    head = topic.split(" - ARTIKEL ", 1)[0].strip()
    return head or "-"


def chunk_text_of(doc: Any) -> str:
    """Teks isi chunk; menangani Document LangChain maupun dict biasa."""
    content = getattr(doc, "page_content", None)
    if content is None and isinstance(doc, dict):
        content = doc.get("text", "")
    return str(content or "")


# --------------------------------------------------------------------------- #
# Kondisi evaluasi
# --------------------------------------------------------------------------- #


def run_condition(core, condition: str, question: str) -> dict[str, Any]:
    """Jalankan satu kondisi pada satu pertanyaan; hasil ternormalisasi."""
    started = time.perf_counter()
    refused = False
    if condition == "rag":
        result = core.answer(question, k=K)
        answer_text = str(result.get("answer", ""))
        refused = bool(result.get("refused", False))
    else:
        answer_text = str(core.llm_only_answer(question))
        refused = core.NO_ANSWER_MARKER.lower() in answer_text.lower()
    latency = time.perf_counter() - started
    return {
        "answer": answer_text,
        "latency_s": latency,
        "refused": refused,
    }


# --------------------------------------------------------------------------- #
# Mode retrieval-only (FR-03, offline, tanpa LLM)
# --------------------------------------------------------------------------- #


def run_retrieval(core, questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ambil chunk teratas per pertanyaan; hitung metrik retrieval, tanpa LLM.

    Selalu mengambil TOP_K_COMPARE chunk teratas sehingga metrik top-K dan
    top-5 bisa dibandingkan dalam satu run (uji top-3 vs top-5).
    """
    # Warm-up: memuat model embedding jangan ikut terukur sebagai latensi query.
    core.retrieve("warmup", k=1)

    try:
        index_size = core.index_size() or K
    except Exception:
        index_size = K

    fetch_k = max(K, TOP_K_COMPARE)
    rows: list[dict[str, Any]] = []
    for q in questions:
        started = time.perf_counter()
        docs = core.retrieve(q["question"], k=fetch_k)
        latency = time.perf_counter() - started

        texts = [chunk_text_of(doc) for doc in docs]
        top1 = texts[0] if texts else ""
        topk_text = "\n".join(texts[:K])
        top5_text = "\n".join(texts[:TOP_K_COMPARE])
        keywords = q["expected_keywords"]
        target_article = q.get("topic", "-")
        headings = [article_heading(t) for t in texts]

        # Diagnostik: peringkat sebenarnya artikel acuan di seluruh index.
        # Panggilan terpisah agar tidak ikut terukur sebagai latensi query di atas.
        target_rank = None
        if q["type"] == "in_scope" and target_article != "-":
            try:
                all_docs = core.retrieve(q["question"], k=index_size)
                for i, doc in enumerate(all_docs):
                    if article_heading(chunk_text_of(doc)) == target_article:
                        target_rank = i + 1
                        break
            except Exception:
                target_rank = None

        if q["type"] == "in_scope":
            hits1 = keyword_hits(top1, keywords)
            hitsk = keyword_hits(topk_text, keywords)
            hits5 = keyword_hits(top5_text, keywords)
            rows.append(
                {
                    "id": q["id"],
                    "question": q["question"],
                    "type": q["type"],
                    "topic": target_article,
                    "top1_hit": bool(hits1),
                    "topk_hit": bool(hitsk),
                    "top5_hit": bool(hits5),
                    "keyword_coverage_atk": len(hitsk) / len(keywords) if keywords else 0.0,
                    "keyword_coverage_at5": len(hits5) / len(keywords) if keywords else 0.0,
                    "keywords_found": "; ".join(hitsk),
                    "keywords_missing": "; ".join(k for k in keywords if k not in hitsk),
                    "in_scope_reflection": None,
                    "top1_article": article_heading(top1),
                    "target_article_in_top1": article_heading(top1) == target_article,
                    "target_article_in_topk": target_article in headings[:K],
                    "target_article_in_top5": target_article in headings[:TOP_K_COMPARE],
                    "target_article_rank": target_rank,
                    "retrieved_articles": "; ".join(h for h in headings if h != "-"),
                    "latency_s": latency,
                    "n_chunks": len(texts),
                    "top1_preview": truncate(top1, 300),
                }
            )
        else:
            rows.append(
                {
                    "id": q["id"],
                    "question": q["question"],
                    "type": q["type"],
                    "topic": q.get("topic", "-"),
                    "top1_hit": None,
                    "topk_hit": None,
                    "top5_hit": None,
                    "keyword_coverage_atk": None,
                    "keyword_coverage_at5": None,
                    "keywords_found": "",
                    "keywords_missing": "",
                    "in_scope_reflection": any(h != "-" for h in headings),
                    "top1_article": headings[0] if headings else "-",
                    "target_article_in_top1": None,
                    "target_article_in_topk": None,
                    "target_article_in_top5": None,
                    "target_article_rank": None,
                    "retrieved_articles": "; ".join(h for h in headings if h != "-"),
                    "latency_s": latency,
                    "n_chunks": len(texts),
                    "top1_preview": truncate(top1, 300),
                }
            )
    return rows


def per_app_stats(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Agregasi metrik retrieval per aplikasi (dari field topic)."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row["type"] != "in_scope":
            continue
        app = app_of_topic(row.get("topic", "-"))
        buckets.setdefault(app, []).append(row)

    stats: list[dict[str, Any]] = []
    for app in sorted(buckets):
        items = buckets[app]
        n = len(items)
        stats.append(
            {
                "app": app,
                "questions": n,
                "top1_rate": sum(1 for r in items if r["top1_hit"]) / n,
                "topk_rate": sum(1 for r in items if r["topk_hit"]) / n,
                "top5_rate": sum(1 for r in items if r["top5_hit"]) / n,
                "coverage": mean([r["keyword_coverage_atk"] for r in items]),
                "coverage5": mean([r["keyword_coverage_at5"] for r in items]),
                "artk_rate": sum(1 for r in items if r["target_article_in_topk"]) / n,
                "art5_rate": sum(1 for r in items if r["target_article_in_top5"]) / n,
            }
        )
    return stats


def write_retrieval_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "id",
        "question",
        "type",
        "topic",
        "top1_hit",
        "topk_hit",
        "top5_hit",
        "keyword_coverage_atk",
        "keyword_coverage_at5",
        "keywords_found",
        "keywords_missing",
        "in_scope_reflection",
        "top1_article",
        "target_article_in_top1",
        "target_article_in_topk",
        "target_article_in_top5",
        "target_article_rank",
        "retrieved_articles",
        "latency_s",
        "n_chunks",
        "top1_preview",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = dict(row)
            for key in (
                "top1_hit",
                "topk_hit",
                "top5_hit",
                "in_scope_reflection",
                "target_article_in_top1",
                "target_article_in_topk",
                "target_article_in_top5",
            ):
                if out[key] is not None:
                    out[key] = str(bool(out[key]))
            for key in ("keyword_coverage_atk", "keyword_coverage_at5"):
                if out[key] is not None:
                    out[key] = f"{out[key]:.3f}"
            out["latency_s"] = f"{out['latency_s']:.4f}"
            writer.writerow({k: out[k] for k in fields})


def build_retrieval_report(rows: list[dict[str, Any]], questions: list[dict[str, Any]]) -> str:
    """Laporan markdown untuk evaluasi retrieval (FR-03)."""
    in_scope = [r for r in rows if r["type"] == "in_scope"]
    out_scope = [r for r in rows if r["type"] == "out_of_scope"]

    top1_rate = sum(1 for r in in_scope if r["top1_hit"]) / len(in_scope) if in_scope else 0.0
    topk_rate = sum(1 for r in in_scope if r["topk_hit"]) / len(in_scope) if in_scope else 0.0
    top5_rate = sum(1 for r in in_scope if r["top5_hit"]) / len(in_scope) if in_scope else 0.0
    mean_cov = mean([r["keyword_coverage_atk"] for r in in_scope])
    mean_cov5 = mean([r["keyword_coverage_at5"] for r in in_scope])
    mean_lat = mean([r["latency_s"] for r in rows])
    art1_rate = (
        sum(1 for r in in_scope if r["target_article_in_top1"]) / len(in_scope)
        if in_scope
        else 0.0
    )
    artk_rate = (
        sum(1 for r in in_scope if r["target_article_in_topk"]) / len(in_scope)
        if in_scope
        else 0.0
    )
    art5_rate = (
        sum(1 for r in in_scope if r["target_article_in_top5"]) / len(in_scope)
        if in_scope
        else 0.0
    )

    lines: list[str] = []
    lines.append("# Laporan Evaluasi Retrieval GuideBot (FR-03)")
    lines.append("")
    lines.append(
        "Evaluasi **retrieval saja** (tanpa LLM, tanpa `GOOGLE_API_KEY`). "
        f"Setiap pertanyaan retrieves {TOP_K_COMPARE} chunk teratas dari index Chroma "
        "(knowledge base multi-aplikasi: `data/panduan_<slug>.txt`) lalu diukur "
        "apakah keyword acuan artikel berada di dalam chunk yang diambil. "
        f"Metrik top-{K} dan top-{TOP_K_COMPARE} dihitung dari run yang sama."
    )
    lines.append("")
    lines.append(
        f"Jumlah pertanyaan: {len(questions)} ({len(in_scope)} in-scope, {len(out_scope)} out-of-scope)."
    )
    lines.append("")
    lines.append("## 1. Ringkasan")
    lines.append("")
    lines.append("| Metrik | Nilai |")
    lines.append("| :--- | ---: |")
    lines.append(f"| Top-1 hit rate (in-scope, n={len(in_scope)}) | {top1_rate:.3f} |")
    lines.append(f"| Top-{K} hit rate (in-scope, n={len(in_scope)}) | {topk_rate:.3f} |")
    lines.append(
        f"| Top-{TOP_K_COMPARE} hit rate (in-scope, n={len(in_scope)}) | {top5_rate:.3f} |"
    )
    lines.append(f"| Rata-rata keyword coverage@{K} (in-scope) | {mean_cov:.3f} |")
    lines.append(
        f"| Rata-rata keyword coverage@{TOP_K_COMPARE} (in-scope) | {mean_cov5:.3f} |"
    )
    lines.append(
        f"| Artikel target ada di top-1 (in-scope) | {art1_rate:.3f} |"
    )
    lines.append(
        f"| Artikel target ada di top-{K} (in-scope) | {artk_rate:.3f} |"
    )
    lines.append(
        f"| Artikel target ada di top-{TOP_K_COMPARE} (in-scope) | {art5_rate:.3f} |"
    )
    lines.append(f"| Rata-rata latensi retrieval (detik, semua pertanyaan) | {mean_lat:.4f} |")
    lines.append("")
    lines.append(
        "Catatan: *hit rate* berbasis keyword (bisa terpenuhi kebetulan bila keyword "
        "yang sama muncul di artikel lain, misalnya `Ctrl+P`), sedangkan "
        "*artikel target* adalah ukuran yang lebih ketat: chunk yang diambil benar-benar "
        "mengambil artikel acuan pertanyaan."
    )
    lines.append("")

    stats = per_app_stats(rows)
    lines.append("## 1b. Rincian per Aplikasi")
    lines.append("")
    if stats:
        lines.append(
            "Pengelompokan per aplikasi pada knowledge base multi-aplikasi "
            "(label aplikasi diambil dari bagian pertama heading artikel acuan)."
        )
        lines.append("")
        lines.append(
            f"| Aplikasi | Jumlah pertanyaan | Top-1 hit rate | Top-{K} hit rate | "
            f"Top-{TOP_K_COMPARE} hit rate | Keyword coverage@{K} | "
            f"Artikel target di top-{K} |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for s in stats:
            lines.append(
                f"| {s['app']} | {s['questions']} | {s['top1_rate']:.3f} | "
                f"{s['topk_rate']:.3f} | {s['top5_rate']:.3f} | {s['coverage']:.3f} | "
                f"{s['artk_rate']:.3f} |"
            )
    else:
        lines.append("Tidak ada pertanyaan in-scope untuk dirinci per aplikasi.")
    lines.append("")

    misses = [r for r in in_scope if not r["top3_hit"]]
    art_misses = [r for r in in_scope if not r["target_article_in_top3"]]
    lines.append("## 2. Rincian per Pertanyaan")
    lines.append("")
    lines.append(
        "| ID | Tipe | Topik | Top-1 hit | Top-3 hit | Coverage@3 | Artikel target di top-3 | "
        "Latensi (s) | Artikel pada chunk top-1 |"
    )
    lines.append(
        "| :--- | :--- | :--- | :--- | :--- | ---: | :--- | ---: | :--- |"
    )
    for row in rows:
        t1 = "n/a" if row["top1_hit"] is None else str(bool(row["top1_hit"]))
        t3 = "n/a" if row["top3_hit"] is None else str(bool(row["top3_hit"]))
        cov = "n/a" if row["keyword_coverage_at3"] is None else f"{row['keyword_coverage_at3']:.3f}"
        a3 = (
            "n/a"
            if row["target_article_in_top3"] is None
            else str(bool(row["target_article_in_top3"]))
        )
        lines.append(
            f"| {row['id']} | {row['type']} | {truncate(row['topic'], 60)} | {t1} | {t3} | "
            f"{cov} | {a3} | {row['latency_s']:.4f} | {truncate(row['top1_article'], 70)} |"
        )
    lines.append("")

    lines.append("## 3. Keyword yang Tidak Ditemukan")
    lines.append("")
    if misses:
        lines.append(
            f"{len(misses)} pertanyaan in-scope **tidak** memuat keyword acuannya pada top-3 chunk. "
            "Penyebab terukur: artikel acuan **utuh** ada di dalam satu chunk, tetapi "
            "peringkat similaritasnya di bawah 3 (lihat tabel di bawah). Kandidat perbaikan: "
            "menambah k saat retrieve, memperbaiki embedding, menambah reranking, atau "
            "memilih frasa pertanyaan yang lebih spesifik."
        )
        lines.append("")
        lines.append(
            "| ID | Pertanyaan | Topik | Keyword hilang | Chunk top-1 | Peringkat artikel acuan |"
        )
        lines.append("| :--- | :--- | :--- | :--- | :--- | ---: |")
        for row in misses:
            rank = row.get("target_article_rank")
            rank_text = f"#{rank}" if rank else "tidak ditemukan di index"
            lines.append(
                f"| {row['id']} | {truncate(row['question'], 90)} | {truncate(row['topic'], 60)} | "
                f"{truncate(row['keywords_missing'], 90) or '-'} | {truncate(row['top1_article'], 70)} | "
                f"{rank_text} |"
            )
    else:
        lines.append("Tidak ada: seluruh pertanyaan in-scope memuat keyword acuannya pada top-3 chunk.")
    lines.append("")

    lines.append("## 3b. Artikel Acuan yang Tidak Retrieved")
    lines.append("")
    if art_misses:
        lines.append(
            f"{len(art_misses)} pertanyaan in-scope **tidak** menarik artikel acuannya sendiri "
            "ke dalam top-3 chunk, walau beberapa keyword acuan kebetulan muncul di artikel lain."
        )
        lines.append("")
        lines.append(
            "| ID | Pertanyaan | Artikel acuan | Peringkat artikel acuan | Chunk yang benar-benar ditarik |"
        )
        lines.append("| :--- | :--- | :--- | ---: | :--- |")
        for row in art_misses:
            rank = row.get("target_article_rank")
            rank_text = f"#{rank}" if rank else "tidak ditemukan di index"
            lines.append(
                f"| {row['id']} | {truncate(row['question'], 90)} | {truncate(row['topic'], 60)} | "
                f"{rank_text} | {truncate(row['retrieved_articles'], 120) or '-'} |"
            )
    else:
        lines.append(
            "Tidak ada: artikel acuan seluruh pertanyaan in-scope berada di dalam top-3 chunk."
        )
    lines.append("")

    lines.append("## 4. Pertanyaan Out-of-Scope")
    lines.append("")
    lines.append(
        "Pertanyaan out-of-scope **diharapkan** tetap retrieves sesuatu; metrik yang diukur "
        "adalah apakah LLM kemudian menolak menjawab. Kolom berikut hanya untuk pemeriksaan "
        "mata: apakah chunk yang ditarik menyangkut topik dokumen."
    )
    lines.append("")
    lines.append("| ID | Pertanyaan | Artikel pada chunk top-1 | Chunk memuat heading ARTIKEL |")
    lines.append("| :--- | :--- | :--- | :--- |")
    for row in out_scope:
        lines.append(
            f"| {row['id']} | {truncate(row['question'], 90)} | "
            f"{truncate(row['top1_article'], 70)} | {row['in_scope_reflection']} |"
        )
    lines.append("")

    lines.append("## 5. Catatan Metodologis")
    lines.append("")
    lines.append(
        "- `top1_hit` / `top3_hit`: benar bila minimal satu `expected_keywords` "
        "terdapat pada chunk (case-insensitive, batas kata)."
    )
    lines.append(
        "- `keyword_coverage@3`: fraksi `expected_keywords` yang terdapat pada gabungan "
        "isi top-3 chunk."
    )
    lines.append(
        "- Metrik ini mengukur retrieval saja (FR-03). Kualitas jawaban akhir tetap "
        "menunggu live run yang membutuhkan `GOOGLE_API_KEY`."
    )
    lines.append(
        "- Chunk diambil dari index Chroma hasil `python ingest.py`; jalankan ulang "
        "ingest bila dokumen sumber berubah."
    )
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Keluaran
# --------------------------------------------------------------------------- #


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "id",
                "question",
                "type",
                "topic",
                "condition",
                "answer",
                "latency_s",
                "refused",
                "keyword_coverage",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def per_app_live_stats(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Agregasi metrik live (coverage, refusal, latensi) per aplikasi."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row["type"] == "in_scope":
            app = app_of_topic(row.get("topic", "-"))
        else:
            app = "OUT OF SCOPE"
        buckets.setdefault(app, []).append(row)

    stats: list[dict[str, Any]] = []
    for app in sorted(buckets):
        items = buckets[app]
        in_scope = [r for r in items if r["type"] == "in_scope"]
        out_scope = [r for r in items if r["type"] == "out_of_scope"]
        coverage = [
            float(r["keyword_coverage"])
            for r in in_scope
            if str(r["keyword_coverage"]) != ""
        ]
        refusal_rate = (
            sum(
                1
                for r in out_scope
                if str(r["refused"]).strip().lower() in ("true", "1", "yes")
            )
            / len(out_scope)
            if out_scope
            else 0.0
        )
        stats.append(
            {
                "app": app,
                "questions": len(items),
                "in_scope": len(in_scope),
                "coverage": mean(coverage),
                "refusal_rate": refusal_rate,
                "latency": mean([float(r["latency_s"]) for r in items]),
            }
        )
    return stats


def build_report(rows: list[dict[str, Any]], questions: list[dict[str, Any]]) -> str:
    """Susun laporan markdown: ringkasan per kondisi + tabel per pertanyaan."""
    topic_by_id = {q["id"]: q.get("topic", "-") for q in questions}
    lines: list[str] = []
    lines.append("# Laporan Evaluasi GuideBot")
    lines.append("")
    lines.append(
        "Perbandingan dua kondisi: **baseline** (LLM polos, tanpa konteks dokumen) "
        "dan **rag** (GuideBot dengan retrieval top-3 dari knowledge base "
        "multi-aplikasi `data/panduan_<slug>.txt`)."
    )
    lines.append("")
    lines.append(
        f"Jumlah pertanyaan: {len(questions)} "
        f"({sum(1 for q in questions if q['type'] == 'in_scope')} in-scope, "
        f"{sum(1 for q in questions if q['type'] == 'out_of_scope')} out-of-scope)."
    )
    lines.append("")
    lines.append("## 1. Ringkasan Perbandingan")
    lines.append("")

    summary: dict[str, dict[str, float]] = {}
    for condition in ("baseline", "rag"):
        cond_rows = [r for r in rows if r["condition"] == condition]
        in_scope = [r for r in cond_rows if r["type"] == "in_scope"]
        out_scope = [r for r in cond_rows if r["type"] == "out_of_scope"]
        coverage = [
            float(r["keyword_coverage"])
            for r in in_scope
            if str(r["keyword_coverage"]) != ""
        ]
        refusal_rate = (
            sum(
                1
                for r in out_scope
                if str(r["refused"]).strip().lower() in ("true", "1", "yes")
            )
            / len(out_scope)
            if out_scope
            else 0.0
        )
        latencies = [float(r["latency_s"]) for r in cond_rows]
        summary[condition] = {
            "coverage": mean(coverage),
            "refusal_rate": refusal_rate,
            "latency": mean(latencies),
        }

    lines.append("| Metrik | Baseline (LLM polos) | GuideBot RAG |")
    lines.append("| :--- | ---: | ---: |")
    lines.append(
        f"| Rata-rata keyword coverage (in-scope, n="
        f"{sum(1 for q in questions if q['type'] == 'in_scope')}) | "
        f"{summary['baseline']['coverage']:.3f} | {summary['rag']['coverage']:.3f} |"
    )
    lines.append(
        f"| Tingkat penolakan pada out-of-scope (n="
        f"{sum(1 for q in questions if q['type'] == 'out_of_scope')}) | "
        f"{summary['baseline']['refusal_rate']:.3f} | {summary['rag']['refusal_rate']:.3f} |"
    )
    lines.append(
        f"| Rata-rata latensi (detik) | {summary['baseline']['latency']:.3f} | "
        f"{summary['rag']['latency']:.3f} |"
    )
    lines.append("")

    stats = per_app_live_stats(rows)
    lines.append("## 1b. Rincian per Aplikasi")
    lines.append("")
    if stats:
        lines.append(
            "| Aplikasi | Jumlah pertanyaan | In-scope | Keyword coverage | "
            "Tingkat penolakan (out-of-scope) | Rata-rata latensi (s) |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for s in stats:
            lines.append(
                f"| {s['app']} | {s['questions']} | {s['in_scope']} | "
                f"{s['coverage']:.3f} | {s['refusal_rate']:.3f} | {s['latency']:.3f} |"
            )
    else:
        lines.append("Tidak ada data per aplikasi untuk ditampilkan.")
    lines.append("")

    for condition, label in (("baseline", "2.1 Baseline — LLM polos"), ("rag", "2.2 GuideBot RAG")):
        cond_rows = [r for r in rows if r["condition"] == condition]
        lines.append(f"## {label}")
        lines.append("")
        lines.append("| ID | Tipe | Topik | Refused | Coverage | Latensi (s) | Jawaban (200 karakter pertama) |")
        lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | :--- |")
        for row in cond_rows:
            coverage = row["keyword_coverage"]
            lines.append(
                f"| {row['id']} | {row['type']} | {topic_by_id.get(row['id'], '-')} | "
                f"{row['refused']} | "
                f"{coverage if coverage != '' else 'n/a'} | {row['latency_s']} | "
                f"{truncate(row['answer'])} |"
            )
        lines.append("")

    lines.append("## 3. Jawaban Referensi Manual")
    lines.append("")
    lines.append("| ID | Pertanyaan | Topik | Jawaban Referensi |")
    lines.append("| :--- | :--- | :--- | :--- |")
    for q in questions:
        lines.append(
            f"| {q['id']} | {truncate(q['question'], 120)} | {q['topic']} | "
            f"{truncate(q.get('reference_answer', ''), 300)} |"
        )
    lines.append("")

    lines.append("## 4. Catatan Metodologis")
    lines.append("")
    lines.append(
        "- `keyword_coverage` = fraksi `expected_keywords` yang ditemukan pada jawaban "
        "(case-insensitive, batas kata). Keyword taken dari teks artikel acuan, bukan dari "
        "jawaban LLM."
    )
    lines.append(
        "- `refused` pada kondisi baseline dihitung bila jawaban memuat penanda penolakan; "
        "pada kondisi RAG memakai flag `refused` dari modul inti."
    )
    lines.append(
        "- Skor keyword coverage adalah metrik substitusi, bukan penilaian faithfulness "
        "penuh; verifikasi manual terhadap jawaban referensi tetap diperlukan untuk penulisan paper."
    )
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Mode dry-run
# --------------------------------------------------------------------------- #


def dry_run(questions: list[dict[str, Any]], out: Path) -> int:
    print("MODE DRY-RUN — tidak ada panggilan LLM, hanya simulasi baris keluaran.")
    print(f"Dataset: {len(questions)} pertanyaan")
    print("")
    for q in questions:
        print(f"[{q['id']}] ({q['type']}) {q['topic']}")
        print(f"  Pertanyaan : {q['question']}")
        print(f"  Keyword    : {', '.join(q['expected_keywords']) if q['expected_keywords'] else '-'}")
        print(f"  Referensi  : {q['reference_answer']}")
        print("  Rencana baris:")
        for condition in ("baseline", "rag"):
            print(
                f"    - id={q['id']}, condition={condition}, "
                f"keyword_coverage={'0.000 (n/a untuk out_of_scope)' if q['type'] != 'in_scope' else 'dihitung setelah jawaban'}"
            )
        print("")
    print(
        f"Total baris yang akan ditulis: {len(questions) * 2} "
        f"({len(questions)} pertanyaan x 2 kondisi) -> {out / 'eval_results.csv'}"
    )
    return 0


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def retrieval_only(questions: list[dict[str, Any]], out: Path) -> int:
    """Mode FR-03: ukur retrieval top-k secara offline, tanpa LLM dan tanpa API key."""
    try:
        import guidebot_core as core
    except ImportError as exc:
        print(
            "Modul inti 'guidebot_core' belum bisa diimpor: "
            f"{exc}\n"
            "Pastikan dependensi terpasang (pip install -r requirements.txt) dan "
            "file guidebot_core.py tersedia di root proyek.\n"
            "Laporan retrieval tidak dibuat."
        )
        return 1

    try:
        size = core.index_size()
    except Exception:
        size = 0
    if not size:
        print(
            "Index Chroma kosong atau belum ada.\n"
            "Jalankan dulu: python ingest.py\n"
            "Lalu ulangi: python eval.py --retrieval-only\n"
            "Laporan retrieval tidak dibuat."
        )
        return 1

    print(f"Evaluasi retrieval (FR-03) offline — tanpa LLM, tanpa GOOGLE_API_KEY.")
    print(f"Jumlah chunk di index: {size}")
    print(f"Top-k: {K} | pertanyaan: {len(questions)}")
    print("")

    try:
        rows = run_retrieval(core, questions)
    except Exception as exc:
        print(
            f"Retrieval gagal: {type(exc).__name__}: {exc}\n"
            "Laporan retrieval tidak dibuat."
        )
        return 1

    csv_path = out / "retrieval_results.csv"
    report_path = out / "retrieval_report.md"
    write_retrieval_csv(rows, csv_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(build_retrieval_report(rows, questions), encoding="utf-8")

    in_scope = [r for r in rows if r["type"] == "in_scope"]
    out_scope = [r for r in rows if r["type"] == "out_of_scope"]
    top1_rate = sum(1 for r in in_scope if r["top1_hit"]) / len(in_scope) if in_scope else 0.0
    top3_rate = sum(1 for r in in_scope if r["top3_hit"]) / len(in_scope) if in_scope else 0.0
    mean_cov = mean([r["keyword_coverage_at3"] for r in in_scope])
    mean_lat = mean([r["latency_s"] for r in rows])
    art1_rate = (
        sum(1 for r in in_scope if r["target_article_in_top1"]) / len(in_scope)
        if in_scope
        else 0.0
    )
    art3_rate = (
        sum(1 for r in in_scope if r["target_article_in_top3"]) / len(in_scope)
        if in_scope
        else 0.0
    )

    print("=== Ringkasan Evaluasi Retrieval ===")
    print(f"Top-1 hit rate  (in-scope, n={len(in_scope)}) : {top1_rate:.3f}")
    print(f"Top-3 hit rate  (in-scope, n={len(in_scope)}) : {top3_rate:.3f}")
    print(f"Rata-rata keyword coverage@3 (in-scope)     : {mean_cov:.3f}")
    print(f"Artikel acuan ada di top-1 (in-scope)        : {art1_rate:.3f}")
    print(f"Artikel acuan ada di top-3 (in-scope)        : {art3_rate:.3f}")
    print(f"Rata-rata latensi retrieval (detik)         : {mean_lat:.4f}")
    print("")
    misses = [r for r in in_scope if not r["top3_hit"]]
    if misses:
        print(f"PERINGATAN: {len(misses)} pertanyaan in-scope tidak retrieve keyword-nya pada top-3:")
        for row in misses:
            print(
                f"  - {row['id']} \"{row['question']}\" "
                f"(keyword hilang: {row['keywords_missing'] or '-'}; "
                f"artikel top-1: {row['top1_article']})"
            )
    else:
        print("Semua pertanyaan in-scope retrieve minimal satu keyword pada top-3 chunk.")
    art_misses = [r for r in in_scope if not r["target_article_in_top3"]]
    if art_misses:
        print("")
        print(
            f"CATATAN: {len(art_misses)} pertanyaan in-scope tidak menarik artikel "
            "acuannya ke top-3 (keyword-nya kebetulan cocok di artikel lain):"
        )
        for row in art_misses:
            print(
                f"  - {row['id']} \"{row['question']}\" "
                f"(artikel acuan: {row['topic']}; ditarik: {row['retrieved_articles']})"
            )
    if out_scope:
        print("")
        print("Out-of-scope (chunk yang ditarik; penolakan LLM dinilai pada live run):")
        for row in out_scope:
            print(
                f"  - {row['id']} \"{row['question']}\" -> {row['top1_article']} "
                f"(memuat heading ARTIKEL: {row['in_scope_reflection']})"
            )
    print("")
    print(f"Tersimpan: {csv_path}")
    print(f"Tersimpan: {report_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluasi GuideBot (baseline LLM polos vs RAG top-3)."
    )
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument(
        "--questions-glob",
        type=Path,
        default=None,
        help=(
            "Pola glob file pertanyaan per aplikasi "
            "(mis. data/questions_*.json). Bila diisi, semua file digabung "
            "menjadi satu dataset, menggantikan --questions."
        ),
    )
    parser.add_argument(
        "--build-dataset",
        action="store_true",
        help=(
            "Gabungkan seluruh data/questions_<slug>.json menjadi "
            "data/test_questions.json lalu keluar."
        ),
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Cetak pertanyaan dan rencana baris tanpa memanggil LLM.",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help=(
            "Ukur retrieval FR-03 secara offline (top-1/top-3 hit, coverage@3). "
            "Tidak memanggil LLM dan tidak membutuhkan GOOGLE_API_KEY."
        ),
    )
    parser.add_argument(
        "--pacing",
        type=float,
        default=4.5,
        help=(
            "Jeda (detik) antar panggilan LLM. Free tier Gemini membatasi "
            "permintaan per menit; default 4.5 s menjaga di bawah batas 15/menit."
        ),
    )
    args = parser.parse_args()

    if args.build_dataset:
        try:
            merged = merge_questions(ROOT / "data")
        except (ValueError, json.JSONDecodeError) as exc:
            print(f"Gagal menggabungkan dataset: {exc}", file=sys.stderr)
            return 1
        write_questions(merged, DEFAULT_QUESTIONS)
        in_scope = sum(1 for q in merged if q["type"] == "in_scope")
        print(
            f"Tersimpan: {DEFAULT_QUESTIONS} "
            f"({len(merged)} pertanyaan: {in_scope} in-scope, "
            f"{len(merged) - in_scope} out-of-scope)"
        )
        return 0

    source = args.questions_glob or args.questions
    if not source.exists() and not any(source.parent.glob(source.name)):
        print(f"Sumber pertanyaan tidak ditemukan: {source}", file=sys.stderr)
        return 1

    try:
        questions = load_questions(source)
    except (ValueError, json.JSONDecodeError, FileNotFoundError) as exc:
        print(f"Gagal membaca dataset: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        return dry_run(questions, args.out)

    if args.retrieval_only:
        # Jalur offline: tidak butuh GOOGLE_API_KEY dan tidak memanggil LLM.
        return retrieval_only(questions, args.out)

    # Deteksi API key sebelum import berat (langchain/chromadb) agar pesan jelas.
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass

    import os

    if not (os.getenv("GOOGLE_API_KEY") or "").strip():
        print(NO_KEY_MESSAGE)
        return 0

    try:
        import guidebot_core as core
    except ImportError as exc:
        print(
            "Modul inti 'guidebot_core' belum bisa diimpor: "
            f"{exc}\n"
            "Pastikan dependensi terpasang (pip install -r requirements.txt) dan "
            "file guidebot_core.py tersedia di root proyek.\n"
            "Laporan tidak dibuat."
        )
        return 1

    if not core.llm_available():
        print(NO_KEY_MESSAGE)
        return 0

    pacing = args.pacing
    print(
        f"Menjalankan evaluasi: {len(questions)} pertanyaan x 2 kondisi "
        f"(top-k={K}, jeda {pacing}s antar panggilan)"
    )
    rows: list[dict[str, Any]] = []
    for q in questions:
        for condition in ("baseline", "rag"):
            try:
                res = run_condition(core, condition, q["question"])
                answer_text, latency, refused = res["answer"], res["latency_s"], res["refused"]
            except Exception as exc:  # satu kegagalan tidak menghentikan seluruh evaluasi
                answer_text = f"[ERROR] {type(exc).__name__}: {exc}"
                latency, refused = 0.0, False
            coverage = (
                keyword_coverage(answer_text, q["expected_keywords"])
                if q["type"] == "in_scope"
                else ""
            )
            rows.append(
                {
                    "id": q["id"],
                    "question": q["question"],
                    "type": q["type"],
                    "topic": q.get("topic", "-"),
                    "condition": condition,
                    "answer": answer_text,
                    "latency_s": f"{latency:.4f}",
                    "refused": str(bool(refused)),
                    "keyword_coverage": "" if coverage == "" else f"{coverage:.3f}",
                }
            )
            print(f"  {q['id']} / {condition}: selesai ({latency:.2f}s)")
            # Free tier Gemini membatasi permintaan per menit; jeda mencegah 429.
            if pacing > 0:
                time.sleep(pacing)

    csv_path = args.out / "eval_results.csv"
    report_path = args.out / "eval_report.md"
    write_csv(rows, csv_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(build_report(rows, questions), encoding="utf-8")

    failed = sum(1 for r in rows if str(r["answer"]).startswith("[ERROR]"))
    if failed:
        print("")
        print(f"PERINGATAN: {failed} dari {len(rows)} baris berakhir dengan error.")
        print(
            "Contoh: dep yang belum terpasang (langchain-chroma, langchain-google-genai) "
            "atau API key tidak valid. Periksa errornya di eval_results.csv."
        )
    print("")
    print(f"Tersimpan: {csv_path}")
    print(f"Tersimpan: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
