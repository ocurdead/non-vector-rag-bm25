📘 Non-Vector RAG using BM25

Speech and Language Processing (SLP3) Q&A System

📌 Overview

This project implements a Retrieval-Augmented Generation (RAG) system without using embeddings or vector databases, as required by the evaluation task.

The system answers user questions by retrieving relevant passages from the textbook
Speech and Language Processing (3rd Edition, draft) by Jurafsky & Martin, using classical Information Retrieval (IR) techniques.

🎯 Objective

Build a RAG pipeline using keyword-based retrieval
Avoid all modern vector abstractions (embeddings, vector DBs)
Demonstrate understanding of IR fundamentals
Generate answers strictly grounded in retrieved context

📚 Knowledge Source

Book: Speech and Language Processing (3rd Edition, draft)

Authors: Dan Jurafsky, James H. Martin

Source: https://web.stanford.edu/~jurafsky/slp3/

🧠 System Architecture
User Query
   ↓
Query Preprocessing
   ↓
BM25 Retrieval (Top-K Chunks)
   ↓
Context-Restricted LLM Prompt
   ↓
Answer with Page Citations

🔍 Retrieval Method

Algorithm: Okapi BM25 (implemented from scratch)

Why BM25?

Handles term frequency saturation
Normalizes for document length
Performs well on long textbook content
Interpretable and theory-driven

✂️ Chunking Strategy

PDF text is extracted page-by-page
Sentence-based chunking with overlapping windows
Overlap preserves context across boundaries
PDF text fragmentation (hyphenation, newlines) is corrected before chunking

🧹 Query Preprocessing

Lowercasing
Tokenization
Stopword removal
Punctuation removal

This improves retrieval accuracy and reduces noise.

🤖 Generation Strategy

Only the top 3 retrieved chunks are passed to the LLM

The model is explicitly instructed to:
Answer only using provided context
Include page numbers in the response

This minimizes hallucinations and ensures grounded answers

🔐 API Key & Security
The LLM API key is managed using environment variables (not hard-coded).

Set the API key

Windows (PowerShell):
$env:GROQ_API_KEY="your_api_key_here"

Linux / macOS:
export GROQ_API_KEY="your_api_key_here"

▶️ How to Run
1️⃣ Clone the repository
git clone <your-repo-url>
cd rag_bm25

2️⃣ Create virtual environment
python -m venv venv
venv\Scripts\activate   # Windows

3️⃣ Install dependencies
pip install -r requirements.txt

4️⃣ Add the textbook PDF

Place slp3.pdf in the project root directory.

5️⃣ Run the system
python rag.py

💬 Example Interaction
❓ Question:What is Sociotechnical issues

🔍 Searching...

📚 Retrieved sources:
   1. Page 283 (relevance: 10.02)
   2. Page 5 (relevance: 8.10)
   3. Page 4 (relevance: 7.80)
   4. Page 598 (relevance: 6.48)
   5. Page 608 (relevance: 6.39)

💭 Generating answer...
======================================================================
📖 ANSWER:
======================================================================
Sociotechnical issues refer to problems that go beyond purely technical aspects, particularly in dealing with low-resource languages (Page 283). These issues include the lack of involvement of native speakers in content selection, language technology, and evaluation, which can result in 
low-quality data (Page 283). Additionally, sociotechnical issues involve the allocation of resources, such as the tendency to focus on languages paired with English, and the potential for biased or incorrect translations (Page 283).
======================================================================

❓ Question: exit

Goodbye!

🚫 Explicitly Not Used

❌ Vector databases (Chroma, Pinecone, FAISS)
❌ Embedding models (BERT, OpenAI, SentenceTransformers)
❌ Semantic search

This project strictly follows a non-vector IR approach.

📁 Project Structure
rag_bm25/
│
├── rag.py              # Main RAG pipeline
├── reasoning.md        # Design and algorithm explanation
├── README.md           # Project documentation
├── requirements.txt    # Dependencies
└── slp3.pdf            # Textbook (not included in repo)

✅ Conclusion

This project demonstrates a classical, interpretable RAG system built using Information Retrieval fundamentals. By leveraging BM25 and controlled generation, it provides accurate, grounded answers without relying on modern vector-based techniques.