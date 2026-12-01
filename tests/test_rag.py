from types import SimpleNamespace

import pytest
from conftest import FakeClaude, citation, text_block

from ragsearch.rag import MissingCredentialsError, answer_question, build_messages
from ragsearch.search import SearchResult


def _result(i, page=None):
    return SearchResult(
        chunk_id=i,
        content=f"content {i}",
        source=f"doc{i}.md",
        title=f"Doc {i}",
        page=page,
        chunk_index=0,
        score=0.5,
    )


def _response(content, stop_reason="end_turn"):
    return SimpleNamespace(content=content, stop_reason=stop_reason, model="claude-opus-5-5")


def test_build_messages_sends_chunks_as_citable_documents():
    messages = build_messages("question?", [_result(1, page=3)])
    doc, question = messages[0]["content"]
    assert doc["type"] == "document"
    assert doc["citations"] == {"enabled": True}
    assert doc["title"] == "Doc 1 (doc1.md, p. 3)"
    assert question == {"type": "text", "text": "question?"}


def test_answer_maps_citations_back_to_sources():
    results = [_result(1), _result(2, page=7)]
    claude = FakeClaude(
        _response(
            [
                SimpleNamespace(type="thinking", thinking=""),
                text_block("Answer part one. "),
                text_block("Part two.", [citation(1, "content 2"), citation(1, "content 2")]),
            ]
        )
    )
    answer = answer_question(claude, "q", results, model="m", effort="low")

    assert answer.answer == "Answer part one. Part two."
    assert [(c.source, c.page, c.cited_text) for c in answer.citations] == [
        ("doc2.md", 7, "content 2")  # de-duplicated
    ]
    call = claude.calls[0]
    assert call["model"] == "m"
    assert call["output_config"] == {"effort": "low"}
    assert call["fallbacks"] == "default"


def test_refusal_is_reported():
    claude = FakeClaude(_response([], stop_reason="refusal"))
    answer = answer_question(claude, "q", [_result(1)])
    assert answer.refused


def test_missing_credentials_become_a_clear_error():
    def create(**_):
        # What the SDK raises when no API key / token / profile is configured.
        raise TypeError('"Could not resolve authentication method. Expected one of api_key"')

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    with pytest.raises(MissingCredentialsError):
        answer_question(client, "q", [_result(1)])


def test_no_results_skips_the_api_call():
    claude = FakeClaude(_response([]))
    answer = answer_question(claude, "q", [])
    assert claude.calls == []
    assert "No documents" in answer.answer
