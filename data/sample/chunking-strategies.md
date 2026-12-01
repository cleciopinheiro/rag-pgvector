# Chunking strategies

Chunking is how documents are split before they are embedded. It has a large effect on retrieval quality, often larger than the choice of embedding model.

## Why chunk at all

Embedding models have an input limit, and a single vector for a long document blurs many topics together. Smaller chunks produce focused vectors, so a question about one detail matches the passage that contains it.

## Chunk size and overlap

Chunks that are too small lose context: a sentence like "it was released in 2021" is useless without the paragraph around it. Chunks that are too large dilute the signal and waste the language model's context window. A size of roughly 500 to 1,000 characters is a common starting point.

Overlap repeats the end of one chunk at the start of the next. A fact that falls on a boundary can then be retrieved from either side. An overlap of 10 to 20 percent of the chunk size is typical.

## Respecting structure

Splitting at arbitrary character positions cuts sentences in half. Better splitters work recursively: first by paragraph, then by sentence, and only as a last resort by character count. This project packs whole paragraphs into chunks and falls back to sentences only when a paragraph is too long. For PDFs, each page is chunked separately so citations can point to a page number.
