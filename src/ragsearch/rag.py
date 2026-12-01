"""Retrieval-Augmented Generation: answer a question with Claude, grounded on retrieved chunks.

Each retrieved chunk is sent as a `document` content block with citations enabled, so the
answer comes back with exact quotes pointing at the chunk (and file/page) it came from.
"""

from dataclasses import dataclass, field

import anthropic

from .search import SearchResult

SYSTEM_PROMPT = """\
You answer questions using only the documents provided in the user's message.

- Base every statement on those documents and cite them. Do not use outside knowledge.
- If the documents do not contain the answer, say so plainly and, if useful, mention what \
they do cover.
- Answer in the same language as the question. Be concise: a short paragraph or a few \
bullet points is usually enough.
"""


class MissingCredentialsError(RuntimeError):
    pass


@dataclass
class Citation:
    source: str
    title: str
    page: int | None
    cited_text: str


@dataclass
class Answer:
    answer: str
    citations: list[Citation] = field(default_factory=list)
    sources: list[SearchResult] = field(default_factory=list)
    model: str | None = None
    refused: bool = False


def _document_title(result: SearchResult) -> str:
    page = f", p. {result.page}" if result.page else ""
    return f"{result.title} ({result.source}{page})"


def build_messages(question: str, results: list[SearchResult]) -> list[dict]:
    documents = [
        {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": r.content},
            "title": _document_title(r),
            "citations": {"enabled": True},
        }
        for r in results
    ]
    return [{"role": "user", "content": [*documents, {"type": "text", "text": question}]}]


def answer_question(
    client: anthropic.Anthropic,
    question: str,
    results: list[SearchResult],
    model: str = "claude-opus-5-5",
    effort: str = "medium",
    max_tokens: int = 16000,
) -> Answer:
    if not results:
        return Answer(answer="No documents matched this question. Ingest some files first.")

    try:
        response = client.beta.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            messages=build_messages(question, results),
            output_config={"effort": effort},
            # If a safety classifier declines, the API retries on a fallback model in the
            # same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except TypeError as exc:
        # The SDK raises TypeError (before any request) when no credentials are configured.
        if "authentication" in str(exc).lower():
            raise MissingCredentialsError(
                "No Anthropic credentials found. Set ANTHROPIC_API_KEY (see .env.example)."
            ) from exc
        raise

    if response.stop_reason == "refusal":
        return Answer(
            answer="The model declined to answer this question.",
            sources=results,
            model=response.model,
            refused=True,
        )

    parts: list[str] = []
    citations: list[Citation] = []
    seen: set[tuple[int, str]] = set()
    for block in response.content:
        if block.type != "text":
            continue  # thinking / fallback blocks
        parts.append(block.text)
        for cit in getattr(block, "citations", None) or []:
            index = getattr(cit, "document_index", None)
            if index is None or not 0 <= index < len(results):
                continue
            key = (index, cit.cited_text)
            if key in seen:
                continue
            seen.add(key)
            source = results[index]
            citations.append(
                Citation(
                    source=source.source,
                    title=source.title,
                    page=source.page,
                    cited_text=cit.cited_text.strip(),
                )
            )

    return Answer(
        answer="".join(parts).strip(),
        citations=citations,
        sources=results,
        model=response.model,
    )
