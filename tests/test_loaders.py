import pytest

from ragsearch.loaders import UnsupportedFileError, iter_files, load_bytes, title_for


def test_markdown_title_from_heading():
    sections = load_bytes(b"# My Title\n\nBody text.", "notes.md")
    assert sections == [("# My Title\n\nBody text.", None)]
    assert title_for(sections, "notes.md") == "My Title"


def test_title_falls_back_to_file_name():
    sections = load_bytes(b"plain text", "dir/report.txt")
    assert title_for(sections, "dir/report.txt") == "report"


def test_empty_file_has_no_sections():
    assert load_bytes(b"   \n", "empty.txt") == []


def test_unsupported_extension():
    with pytest.raises(UnsupportedFileError):
        load_bytes(b"x", "image.png")


def test_iter_files_filters_and_sorts(tmp_path):
    (tmp_path / "b.md").write_text("b")
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "skip.png").write_bytes(b"")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.MD").write_text("c")
    names = [p.relative_to(tmp_path).as_posix() for p in iter_files(tmp_path)]
    assert names == ["a.txt", "b.md", "sub/c.MD"]
