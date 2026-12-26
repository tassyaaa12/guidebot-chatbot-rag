"""Buat data/panduan_<slug>.pdf dari data/panduan_<slug>.txt (fpdf2).

Satu file PDF per aplikasi; layout: judul di halaman pertama, tiap artikel
pada halaman sendiri.
"""

from __future__ import annotations

import re
from pathlib import Path

from fpdf import FPDF

DATA_DIR = Path("data")
HEADING_RE = re.compile(r"^[A-Z][A-Z0-9 ]+ - ARTIKEL \d+ - ")


def build_pdf(src: Path, out: Path) -> int:
    """Buat PDF untuk satu file panduan; kembalikan jumlah halaman."""
    text = src.read_text(encoding="utf-8").strip()
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True)
    pdf.set_margins(20, 15, 20)
    # Font inti (Courier/Helvetica) sudah tersedia bawaan fpdf2.

    preamble: list[str] = []
    articles: list[tuple[str, str]] = []
    for block in blocks:
        lines = block.split("\n")
        if not HEADING_RE.match(lines[0]):
            # Preamble (judul dokumen) dikumpulkan untuk halaman judul.
            preamble.extend(lines)
            continue
        articles.append((lines[0], " ".join(lines[1:]).strip()))

    # Halaman 1: nama aplikasi sebagai judul dokumen.
    pdf.add_page()
    pdf.set_y(80)
    for position, line in enumerate(preamble):
        pdf.set_font("Helvetica", "B", size=16 if position == 0 else 11)
        pdf.multi_cell(pdf.epw, 8 if position == 0 else 6, line, align="C")

    # Tiap artikel pada halaman sendiri.
    for heading, body in articles:
        pdf.add_page()
        # Heading harus occupy satu baris: judul panjang dikecilkan agar tidak
        # terpotong, supaya teks PDF cocok persis dengan heading di TXT.
        size = 12.0
        while size > 8.0:
            pdf.set_font("Helvetica", "B", size=size)
            if pdf.get_string_width(heading) <= pdf.epw:
                break
            size -= 0.5
        pdf.cell(pdf.epw, 8, heading)
        pdf.ln(10)
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(pdf.epw, 6, body)

    pdf.output(str(out))
    return len(pdf.pages)


def main() -> None:
    sources = sorted(DATA_DIR.glob("panduan_*.txt"))
    if not sources:
        print(f"Tidak ada file panduan_*.txt di {DATA_DIR}")
        return
    for src in sources:
        out = src.with_suffix(".pdf")
        pages = build_pdf(src, out)
        print(f"Tersimpan: {out} ({pages} halaman)")


if __name__ == "__main__":
    main()
