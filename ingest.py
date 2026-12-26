"""CLI ingestion: bangun index Chroma dari seluruh file panduan multi-aplikasi.

Pakai: python ingest.py [path_ke_file]
Tanpa argumen: semua file data/panduan_*.txt (satu file per aplikasi).
"""

from __future__ import annotations

import sys

from guidebot_core import (
    CHROMA_DIR,
    EMBEDDING_MODEL_NAME,
    chunk_text,
    ingest,
    load_documents,
)


def _preview_per_app(sources: list[str], per_app: dict[str, int], limit: int = 3) -> list[tuple[str, str]]:
    """Ambil satu pratinjau chunk per aplikasi (kalau tersedia)."""
    previews: list[tuple[str, str]] = []
    seen: set[str] = set()
    for source in sources:
        for doc in load_documents(source):
            for text in chunk_text(doc.page_content):
                app = text.split(" - ARTIKEL ", 1)[0].strip()
                if app in seen or app not in per_app:
                    continue
                seen.add(app)
                previews.append((app, text))
                break
            if len(previews) >= limit:
                break
        if len(previews) >= limit:
            break
    return previews


def main(argv: list[str]) -> int:
    path = argv[1] if len(argv) > 1 else None
    result = ingest(path)

    per_app: dict[str, int] = result.get("per_app", {})
    sources: list[str] = result.get("sources", [])

    print("=== Ingestion GuideBot selesai ===")
    print(f"File sumber     : {len(sources)} file")
    for source in sources:
        print(f"  - {source}")
    print(f"Jumlah chunk    : {result['documents']}")
    print("Chunk per aplikasi:")
    for app in sorted(per_app):
        print(f"  - {app}: {per_app[app]}")
    print(f"Folder output   : {CHROMA_DIR}")
    print(f"Model embedding : {EMBEDDING_MODEL_NAME}")
    print("\n--- Pratinjau chunk (satu per aplikasi) ---")
    previews = _preview_per_app(sources, per_app)
    for number, (app, text) in enumerate(previews, start=1):
        snippet = " ".join(text.split())[:300]
        print(f"[{number}] ({app}) {snippet}...")
    if not previews:
        print("(tidak ada pratinjau)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
