# Reasoning: Non-Vector RAG Implementation

## Overview

This project implements a Retrieval-Augmented Generation (RAG) pipeline without using any vector databases or embedding models. The system is designed to evaluate fundamental Information Retrieval (IR) concepts using keyword-based search over a textbook corpus.

The knowledge source used is *Speech and Language Processing (3rd Edition, draft)* by Jurafsky and Martin.

---

## Why Keyword-Based Retrieval (BM25)?

Modern RAG systems often rely on dense embeddings, but this task explicitly forbids them. Instead, I chose **Okapi BM25**, a classical probabilistic IR algorithm, because:

- It improves upon TF-IDF by handling term frequency saturation
- It normalizes scores by document length
- It performs well on long, structured documents like textbooks
- It is interpretable and grounded in IR theory

BM25 allows precise keyword matching while still accounting for term importance and rarity.

---

## Data Ingestion & Chunking Strategy

- The PDF is parsed page-by-page using PyMuPDF.
- Text fragmentation caused by PDF formatting (hyphenated line breaks and excessive newlines) is corrected before processing.
- Chunking is performed using **sentence boundaries** rather than fixed token lengths.
- Each chunk contains a fixed number of sentences with overlap between adjacent chunks to preserve contextual continuity.

This approach ensures that keyword matches remain semantically meaningful.

---

## Query Preprocessing

Before scoring, both documents and queries are preprocessed by:
- Lowercasing text
- Tokenizing into words
- Removing stopwords (e.g., “the”, “is”)
- Removing punctuation

This reduces noise and improves retrieval relevance.

---

## Retrieval Pipeline

1. User query is preprocessed
2. BM25 scores are computed for all chunks
3. Top 5 most relevant chunks are retrieved
4. Page numbers are preserved for citation

This retrieval step ensures that only the most relevant sections of the textbook are passed to the language model.

---

## Generation with Context Restriction

The generation step uses an LLM only after retrieval. The model is explicitly instructed to:
- Answer **only** using the retrieved context
- Include page numbers in the explanation

To reduce hallucinations, only the top 3 retrieved chunks are included in the prompt.

---

## Security Considerations

The LLM API key is managed using environment variables rather than hard-coded values. This follows best practices for secure credential handling and prevents accidental key exposure in source code repositories.

---

## Conclusion

This implementation demonstrates a classical, interpretable RAG pipeline grounded in Information Retrieval fundamentals. By avoiding vector embeddings and relying on BM25, the system remains compliant with task constraints while still delivering accurate, context-grounded answers.
