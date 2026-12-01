"""Split text into overlapping chunks that respect paragraph and sentence boundaries."""

import re
from dataclasses import dataclass

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    content: str
    index: int
    page: int | None = None


def _split_long(text: str, size: int) -> list[str]:
    """Break a piece longer than `size` into sentences, then hard-wrap as a last resort."""
    pieces: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        while len(sentence) > size:
            cut = sentence.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if sentence:
            pieces.append(sentence)
    return pieces


def _overlap_tail(text: str, overlap: int) -> str:
    """The last ~`overlap` characters of `text`, starting at a sentence boundary when one
    exists in that window, otherwise at a word boundary."""
    if overlap <= 0:
        return ""
    tail = text[-overlap:]
    if len(tail) == len(text):
        return tail.strip()
    sentence = _SENTENCE_END.search(tail)
    if sentence:
        return tail[sentence.end() :].strip()
    space = tail.find(" ")
    return tail[space + 1 :].strip() if space >= 0 else tail.strip()


def split_text(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    """Greedily pack paragraphs (or sentences) into chunks of at most ~`size` characters.

    Each new chunk starts with the last `overlap` characters of the previous one, so a
    fact that straddles a boundary is still retrievable from either side.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[str] = []
    for paragraph in paragraphs:
        paragraph = re.sub(r"\s+", " ", paragraph)
        units.extend(_split_long(paragraph, size) if len(paragraph) > size else [paragraph])

    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}" if current else unit
        if len(candidate) <= size:
            current = candidate
            continue
        chunks.append(current)
        tail = _overlap_tail(current, overlap)
        current = f"{tail}\n\n{unit}" if tail else unit
        if len(current) > size:  # overlap pushed us over: drop it
            current = unit
    if current:
        chunks.append(current)
    return chunks


def chunk_sections(
    sections: list[tuple[str, int | None]], size: int = 1000, overlap: int = 150
) -> list[Chunk]:
    """Chunk each (text, page) section and number the chunks across the whole document."""
    result: list[Chunk] = []
    for text, page in sections:
        for piece in split_text(text, size, overlap):
            result.append(Chunk(content=piece, index=len(result), page=page))
    return result
