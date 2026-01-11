import fitz  # PyMuPDF
import math
import string
from collections import Counter, defaultdict

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize


# Download required NLTK data
try:
    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)
    nltk.download("punkt_tab", quiet=True)
except:
    print("Warning: Could not download NLTK data. Please run manually if needed.")

STOP_WORDS = set(stopwords.words("english"))


def extract_pdf_text(pdf_path):
    """Extract text from PDF file page by page."""
    pages = []
    
    try:
        doc = fitz.open(pdf_path)
        print(f"Successfully opened PDF with {len(doc)} pages")
        
        for page_number, page in enumerate(doc, start=1):
            text = page.get_text()
            if text and text.strip():
                # Preprocessing to fix hyphenation and newlines
                # 1. Remove hyphens at the end of lines (e.g., "seg- \nmenting" -> "segmenting")
                text = text.replace("-\n", "")
                # 2. Replace newlines with spaces to keep words together
                text = text.replace("\n", " ")
                # 3. Optional: Remove multiple spaces created by the above steps
                text = " ".join(text.split())
                # ---------------------------------------------
                
                pages.append({
                    "page": page_number,
                    "text": text
                })
        
        doc.close()
        print(f"Extracted text from {len(pages)} pages")
        return pages
        
    except Exception as e:
        print(f"Error loading PDF: {e}")
        print("Make sure 'slp3.pdf' is in the same directory as this script.")
        return []


def chunk_pages(pages, chunk_size=5, overlap=2):
    """
    Create overlapping chunks from pages using sentence boundaries.
    
    Args:
        pages: List of page dictionaries with 'page' and 'text' keys
        chunk_size: Number of sentences per chunk
        overlap: Number of overlapping sentences between chunks
    """
    chunks = []
    
    for page in pages:
        try:
            sentences = sent_tokenize(page["text"])
            
            for i in range(0, len(sentences), chunk_size - overlap):
                chunk_text = " ".join(sentences[i:i + chunk_size])
                if chunk_text.strip():
                    chunks.append({
                        "page": page["page"],
                        "text": chunk_text
                    })
        except Exception as e:
            print(f"Warning: Error chunking page {page['page']}: {e}")
            continue
    
    print(f"Created {len(chunks)} text chunks")
    return chunks


def preprocess(text):
    """
    Tokenize and preprocess text for BM25.
    - Lowercase
    - Remove stop words
    - Remove punctuation
    """
    tokens = word_tokenize(text.lower())
    tokens = [
        t for t in tokens
        if t not in STOP_WORDS and t not in string.punctuation
    ]
    return tokens


class BM25:
    """
    Okapi BM25 ranking implementation.
    
    BM25 is a probabilistic ranking function that scores documents
    based on query term frequency, document length, and term rarity.
    """
    
    def __init__(self, corpus, k1=1.5, b=0.75):
        """
        Initialize BM25 with corpus.
        
        Args:
            corpus: List of document dictionaries
            k1: Term frequency saturation parameter (default: 1.5)
            b: Length normalization parameter (default: 0.75)
        """
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.N = len(corpus)
        
        self.doc_len = []
        self.avgdl = 0
        self.tf = []
        self.df = defaultdict(int)
        
        self._build_index()
    
    def _build_index(self):
        """Build inverted index for BM25 scoring."""
        total_length = 0
        
        for doc in self.corpus:
            tokens = preprocess(doc["text"])
            frequencies = Counter(tokens)
            
            self.tf.append(frequencies)
            self.doc_len.append(len(tokens))
            total_length += len(tokens)
            
            for term in frequencies:
                self.df[term] += 1
        
        self.avgdl = total_length / self.N if self.N > 0 else 0
        print(f"BM25 index built: {self.N} documents, avg length: {self.avgdl:.1f} tokens")
    
    def score(self, query, doc_index):
        """
        Calculate BM25 score for a document given a query.
        """
        score = 0.0
        query_tokens = preprocess(query)
        doc_tf = self.tf[doc_index]
        doc_length = self.doc_len[doc_index]
        
        for term in query_tokens:
            if term not in doc_tf:
                continue
            
            df = self.df[term]
            # IDF calculation with smoothing
            idf = math.log((self.N - df + 0.5) / (df + 0.5) + 1)
            
            tf = doc_tf[term]
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (
                1 - self.b + self.b * doc_length / self.avgdl
            )
            
            score += idf * (numerator / denominator)
        
        return score
    
    def search(self, query, top_k=5):
        """Search and return top-k documents by BM25 score."""
        scores = []
        
        for i in range(self.N):
            s = self.score(query, i)
            scores.append((s, i))
        
        scores.sort(reverse=True)
        return scores[:top_k]


def retrieve_chunks(query, bm25, chunks, top_k=5):
    """Retrieve top-k most relevant chunks for a query."""
    results = bm25.search(query, top_k)
    
    retrieved = []
    for score, idx in results:
        retrieved.append({
            "page": chunks[idx]["page"],
            "text": chunks[idx]["text"],
            "score": score
        })
    
    return retrieved


from groq import Groq
import os

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "llama-3.3-70b-versatile"   

def generate_answer(query, retrieved_chunks):
    """Generate answer using Groq-hosted LLM based on retrieved context."""
    
    if not retrieved_chunks or all(c['score'] == 0 for c in retrieved_chunks):
        return "No relevant passages found in the document."
    
    # Limit to top 3 chunks to avoid huge prompt
    context_list = []
    for c in retrieved_chunks[:3]:
        clean_text = " ".join(c['text'].split())
        context_list.append(f"(Page {c['page']}): {clean_text}")

    context = "\n".join(context_list)

    prompt = (
        f"You are a helpful RAG assistant.\n"
        f"Answer using ONLY the information below.\n"
        f"Include page numbers in your explanation.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        f"Answer:"
    )

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=350,
            temperature=0.2
        )
        return response.choices[0].message.content.strip()

    except Exception as e:
        return f"Error generating answer: {e}"

def main():
    """Main RAG pipeline execution."""
    pdf_path = "slp3.pdf"  # Speech and Language Processing textbook
    
    print("="*70)
    print("RAG SYSTEM - Speech and Language Processing Q&A")
    print("="*70)
    
    # Step 1: Extract PDF text
    print("\n[1/4] Loading PDF...")
    pages = extract_pdf_text(pdf_path)
    
    if not pages:
        print("Error: Could not load PDF. Exiting.")
        return
    
    # Step 2: Chunk text
    print("\n[2/4] Chunking text...")
    chunks = chunk_pages(pages, chunk_size=5, overlap=2)
    
    if not chunks:
        print("Error: No chunks created. Exiting.")
        return
    
    # Step 3: Build BM25 index
    print("\n[3/4] Building BM25 index...")
    bm25 = BM25(chunks)
    
    # Step 4: Interactive query loop
    print("\n[4/4] System ready!")
    print("="*70)
    print("\nYou can now ask questions about the textbook.")
    print("Type 'exit' to quit.\n")
    
    while True:
        try:
            query = input("❓ Question: ").strip()
            
            if query.lower() in ['exit', 'quit', 'q']:
                print("\nGoodbye!")
                break
            
            if not query:
                continue
            
            # Retrieve relevant chunks
            print("\n🔍 Searching...")
            retrieved = retrieve_chunks(query, bm25, chunks, top_k=5)
            
            # Show retrieved sources
            print("\n📚 Retrieved sources:")
            for i, chunk in enumerate(retrieved, 1):
                print(f"   {i}. Page {chunk['page']} (relevance: {chunk['score']:.2f})")
            
            # Generate answer
            print("\n💭 Generating answer...")
            answer = generate_answer(query, retrieved)
            
            print("\n" + "="*70)
            print("📖 ANSWER:")
            print("="*70)
            print(answer)
            print("="*70 + "\n")
            
        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            continue


if __name__ == "__main__":
    main()