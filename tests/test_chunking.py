import pytest

from ragsearch.chunking import chunk_sections, split_text


def test_short_text_is_one_chunk():
    assert split_text("Hello world.", size=100, overlap=10) == ["Hello world."]


def test_paragraphs_are_packed_up_to_size():
    paragraphs = ["A" * 40, "B" * 40, "C" * 40]
    chunks = split_text("\n\n".join(paragraphs), size=100, overlap=0)
    assert chunks == [f"{'A' * 40}\n\n{'B' * 40}", "C" * 40]


def test_no_chunk_exceeds_size():
    text = " ".join(f"Sentence number {i} has some words in it." for i in range(200))
    chunks = split_text(text, size=300, overlap=50)
    assert len(chunks) > 5
    assert all(len(c) <= 300 for c in chunks)


def test_overlap_repeats_end_of_previous_chunk():
    paragraphs = [f"Paragraph {i} " + "word " * 15 for i in range(6)]
    chunks = split_text("\n\n".join(paragraphs), size=200, overlap=40)
    for previous, current in zip(chunks, chunks[1:], strict=False):
        head = current.split()[0]
        assert head in previous  # next chunk starts with words from the previous one


def test_overlap_starts_at_a_sentence_and_keeps_paragraph_breaks():
    first = "Intro sentence here. " + "filler " * 20 + "end. Last sentence of first."
    chunks = split_text(f"{first}\n\n## Heading", size=len(first) + 5, overlap=40)
    assert chunks[1] == "Last sentence of first.\n\n## Heading"


def test_long_word_is_hard_wrapped():
    chunks = split_text("x" * 250, size=100, overlap=0)
    assert [len(c) for c in chunks] == [100, 100, 50]


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_arguments(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", size=size, overlap=overlap)


def test_chunk_sections_keeps_pages_and_global_index():
    chunks = chunk_sections([("page one", 1), ("page two", 2)], size=100, overlap=0)
    assert [(c.index, c.page, c.content) for c in chunks] == [
        (0, 1, "page one"),
        (1, 2, "page two"),
    ]
