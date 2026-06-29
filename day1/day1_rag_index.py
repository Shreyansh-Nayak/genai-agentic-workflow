"""
Day 1 — RAG Pipeline: Document Ingestion, Chunking & FAISS Indexing
====================================================================
Goal: Load text documents → chunk them → embed with HuggingFace →
      store in a FAISS vector index → run similarity search queries.

No OpenAI key needed today — we use a free local HuggingFace embedder.
"""

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

# ─────────────────────────────────────────────
# STEP 1: LOAD DOCUMENTS
# ─────────────────────────────────────────────
# DirectoryLoader walks the data/ folder and loads every .txt file.
# Each file becomes a LangChain `Document` object with:
#   - page_content : the raw text
#   - metadata     : dict with source file path, etc.

print("=" * 60)
print("STEP 1: Loading documents...")
print("=" * 60)

loader = DirectoryLoader(
    path="data/",
    glob="**/*.txt",          # match all .txt files recursively
    loader_cls=TextLoader,    # use simple text reader
    loader_kwargs={"encoding": "utf-8"},
    show_progress=True,
)

documents = loader.load()
print(f"\n✅ Loaded {len(documents)} document(s)")

for i, doc in enumerate(documents):
    src = os.path.basename(doc.metadata["source"])
    print(f"   [{i+1}] {src} — {len(doc.page_content)} chars")


# ─────────────────────────────────────────────
# STEP 2: CHUNKING
# ─────────────────────────────────────────────
# Why chunk? LLMs have a context window limit. Embedding an entire
# document in one go also loses precision — smaller chunks allow
# retrieval of exactly the relevant passage.
#
# RecursiveCharacterTextSplitter tries to split on:
#   "\n\n" → paragraph breaks  (best)
#   "\n"   → line breaks       (fallback)
#   " "    → word breaks       (last resort)
#   ""     → character level   (never ideal)
#
# chunk_size    = max chars per chunk
# chunk_overlap = chars shared between adjacent chunks (preserves context)

print("\n" + "=" * 60)
print("STEP 2: Chunking documents...")
print("=" * 60)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    length_function=len,
    separators=["\n\n", "\n", " ", ""],
)

chunks = splitter.split_documents(documents)

print(f"\n✅ Created {len(chunks)} chunks from {len(documents)} document(s)")
print(f"   Avg chunk size: {sum(len(c.page_content) for c in chunks) // len(chunks)} chars")

# Preview first 3 chunks
print("\n--- First 3 chunks preview ---")
for i, chunk in enumerate(chunks[:3]):
    src = os.path.basename(chunk.metadata["source"])
    print(f"\n[Chunk {i+1}] Source: {src}")
    print(f"Content: {chunk.page_content[:200]}...")


# ─────────────────────────────────────────────
# STEP 3: EMBEDDING
# ─────────────────────────────────────────────
# Embeddings convert text into dense numerical vectors (lists of floats).
# Similar texts end up close together in this high-dimensional space.
#
# We use "all-MiniLM-L6-v2" — a lightweight but effective model:
#   - 384-dimensional vectors
#   - Fast (runs on CPU in seconds)
#   - Free, downloads automatically from HuggingFace Hub
#
# On Day 2 we can swap to OpenAI's text-embedding-3-small for
# higher quality at the cost of API calls.

print("\n" + "=" * 60)
print("STEP 3: Loading embedding model...")
print("=" * 60)

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},   # change to "cuda" if you have a GPU
    encode_kwargs={"normalize_embeddings": True},  # cosine similarity works better
)

# Quick sanity check — embed one sentence and inspect the vector
test_vector = embeddings.embed_query("What is the leave policy?")
print(f"\n✅ Embedding model loaded")
print(f"   Vector dimensions: {len(test_vector)}")
print(f"   First 5 values: {[round(v, 4) for v in test_vector[:5]]}")


# ─────────────────────────────────────────────
# STEP 4: BUILD FAISS INDEX
# ─────────────────────────────────────────────
# FAISS (Facebook AI Similarity Search) stores all chunk vectors
# and lets us do fast nearest-neighbour search:
#   query text → embed → find top-k closest chunk vectors → return docs
#
# FAISS.from_documents() does three things in one call:
#   1. Embeds all chunks
#   2. Builds the index
#   3. Stores the original text alongside vectors (for retrieval)

print("\n" + "=" * 60)
print("STEP 4: Building FAISS index...")
print("=" * 60)

vectorstore = FAISS.from_documents(
    documents=chunks,
    embedding=embeddings,
)

# Save the index to disk so we can reload it on Day 2 without re-indexing
vectorstore.save_local("faiss_index")

print(f"\n✅ FAISS index built with {len(chunks)} vectors")
print(f"   Index saved to: faiss_index/")


# ─────────────────────────────────────────────
# STEP 5: SIMILARITY SEARCH TEST
# ─────────────────────────────────────────────
# This is the core of RAG retrieval:
#   1. User sends a query string
#   2. We embed the query into a vector
#   3. FAISS finds the k most similar chunk vectors
#   4. We return those chunks as context for the LLM (Day 2)

print("\n" + "=" * 60)
print("STEP 5: Running similarity search queries...")
print("=" * 60)

test_queries = [
    "How many days of annual leave do employees get?",
    "What is the password policy?",
    "How do I raise a support ticket?",
    "What happens if an employee does not return their laptop?",
]

retriever = vectorstore.as_retriever(search_kwargs={"k": 2})  # top-2 chunks

for query in test_queries:
    print(f"\n📌 Query: {query}")
    results = retriever.invoke(query)
    for j, doc in enumerate(results):
        src = os.path.basename(doc.metadata["source"])
        print(f"   Result {j+1} [{src}]: {doc.page_content[:180].strip()}...")


# ─────────────────────────────────────────────
# STEP 6: LOAD FROM DISK (verify persistence)
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: Reloading FAISS index from disk...")
print("=" * 60)

loaded_store = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True,  # required flag in newer LangChain
)

verify_results = loaded_store.similarity_search("sick leave policy", k=1)
print(f"\n✅ Index reloaded successfully")
print(f"   Test query result: {verify_results[0].page_content[:150].strip()}...")

print("\n" + "=" * 60)
print("🎉 Day 1 Complete!")
print("   Next: Day 2 — wire retriever into a full RAG Q&A chain with OpenAI")
print("=" * 60)
