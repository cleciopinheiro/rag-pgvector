"""Read supported files into (text, page) sections."""

import io
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".pdf"}

Section = tuple[str, int | None]


class UnsupportedFileError(ValueError):
    pass


def load_bytes(data: bytes, filename: str) -> list[Section]:
    """Extract text from a file's bytes. PDFs keep their page numbers (1-based)."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileError(
            f"{filename}: unsupported type (use {', '.join(sorted(SUPPORTED_EXTENSIONS))})"
        )
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        return [
            (text, number)
            for number, page in enumerate(reader.pages, start=1)
            if (text := (page.extract_text() or "").strip())
        ]
    text = data.decode("utf-8", errors="replace").strip()
    return [(text, None)] if text else []


def title_for(sections: list[Section], filename: str) -> str:
    """Use the first Markdown heading as title, falling back to the file name."""
    for text, _ in sections[:1]:
        for line in text.splitlines():
            if line.startswith("# "):
                return line[2:].strip()
    return Path(filename).stem


def iter_files(path: Path) -> list[Path]:
    """A single supported file, or every supported file under a directory (sorted)."""
    if path.is_file():
        return [path]
    return sorted(
        p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
