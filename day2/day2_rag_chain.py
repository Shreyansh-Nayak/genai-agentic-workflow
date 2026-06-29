"""
Day 2 — Full RAG Pipeline: Retriever + Groq LLM + Memory
=========================================================
Why Groq instead of HuggingFace?
  ✅ Free tier (generous limits)
  ✅ Blazing fast — 300+ tokens/sec (vs 5–15s on HF free tier)
  ✅ Production-grade models: Llama 3.1, Mistral, Gemma
  ✅ Simple API — same interface as OpenAI

What this script covers:
  1. Reload FAISS index from Day 1
  2. MMR-based retriever
  3. Groq LLM setup (Llama 3.1 70B)
  4. Custom RAG prompt template
  5. RetrievalQA chain — single-turn Q&A with source attribution
  6. ConversationalRetrievalChain — multi-turn chatbot with memory
  7. Chunk tuning experiment
"""

import os
import sys
from dotenv import load_dotenv

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA, ConversationalRetrievalChain
from langchain.prompts import PromptTemplate, ChatPromptTemplate
from langchain.memory import ConversationBufferMemory

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY or GROQ_API_KEY == "gsk_your_key_here":
    print("❌ GROQ_API_KEY not set. Add it to your .env file.")
    print("   Get a free key at: https://console.groq.com → API Keys")
    sys.exit(1)


# ─────────────────────────────────────────────
# STEP 1: RELOAD FAISS INDEX FROM DAY 1
# ─────────────────────────────────────────────

print("=" * 60)
print("STEP 1: Loading FAISS index from Day 1...")
print("=" * 60)

# Looks for the index in day1/ sibling folder, or locally
FAISS_PATH = "../day1/faiss_index"
if not os.path.exists(FAISS_PATH):
    FAISS_PATH = "faiss_index"
if not os.path.exists(FAISS_PATH):
    print("❌ FAISS index not found.")
    print("   Run day1/day1_rag_index.py first, then come back.")
    sys.exit(1)

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

vectorstore = FAISS.load_local(
    FAISS_PATH,
    embeddings,
    allow_dangerous_deserialization=True,
)

print(f"✅ FAISS index loaded from: {FAISS_PATH}")


# ─────────────────────────────────────────────
# STEP 2: CONFIGURE THE RETRIEVER
# ─────────────────────────────────────────────
# search_type="mmr" (Maximal Marginal Relevance):
#   Picks chunks that are both relevant AND diverse.
#   Avoids returning 3 near-identical chunks.
#   fetch_k=10 → consider 10 candidates, return best k=3.

print("\n" + "=" * 60)
print("STEP 2: Configuring retriever (MMR)...")
print("=" * 60)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3, "fetch_k": 10},
)

test_docs = retriever.invoke("What is the leave policy?")
print(f"✅ Retriever ready — {len(test_docs)} chunks per query")
print(f"   Sample: {test_docs[0].page_content[:120].strip()}...")


# ─────────────────────────────────────────────
# STEP 3: GROQ LLM SETUP
# ─────────────────────────────────────────────
# ChatGroq wraps Groq's API in a LangChain-compatible interface.
#
# Available models on Groq free tier:
#   "llama-3.1-70b-versatile"   ← best quality, still very fast
#   "llama-3.1-8b-instant"      ← fastest, slightly lower quality
#   "mixtral-8x7b-32768"        ← great for long-context tasks
#   "gemma2-9b-it"              ← Google's Gemma 2
#
# temperature=0.2 keeps answers factual and grounded.

print("\n" + "=" * 60)
print("STEP 3: Setting up Groq LLM...")
print("=" * 60)

llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model_name="llama-3.1-8b-instant",
    temperature=0.2,
    max_tokens=512,
)

# Quick smoke test
test_response = llm.invoke("Say 'Groq is ready' and nothing else.")
print(f"✅ Groq LLM ready: {test_response.content.strip()}")


# ─────────────────────────────────────────────
# STEP 4: CUSTOM RAG PROMPT TEMPLATE
# ─────────────────────────────────────────────
# The prompt glues retrieved context + user question together.
# Key rules baked into the prompt:
#   → Only use the provided context (no hallucination)
#   → Admit when the answer isn't in the docs
#   → Be concise

print("\n" + "=" * 60)
print("STEP 4: Building custom RAG prompt template...")
print("=" * 60)

RAG_PROMPT = PromptTemplate(
    template="""You are a helpful assistant for Acme Corp employees.
Use ONLY the context below to answer the question.
If the answer is not found in the context, say "I don't have that information in the provided documents."
Be clear, concise, and professional.

Context:
{context}

Question: {question}

Answer:""",
    input_variables=["context", "question"],
)

print("✅ Prompt template ready")


# ─────────────────────────────────────────────
# STEP 5: RetrievalQA CHAIN (single-turn)
# ─────────────────────────────────────────────
# Perfect for one-shot Q&A where you don't need conversation history.
# return_source_documents=True shows you which chunks were used —
# critical for debugging and building trust in the system.

print("\n" + "=" * 60)
print("STEP 5: RetrievalQA chain — single-turn Q&A...")
print("=" * 60)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",          # stuff all chunks into one prompt
    retriever=retriever,
    return_source_documents=True,
    chain_type_kwargs={"prompt": RAG_PROMPT},
)

test_questions = [
    "How many days of annual leave do employees get?",
    "What is the minimum password length?",
    "What is the SLA for a P1 support ticket?",
    "Can I use Safari to access AcmeSuite?",
]

print("\n--- Testing RetrievalQA ---")
for q in test_questions:
    print(f"\n❓ {q}")
    result = qa_chain.invoke({"query": q})
    print(f"💬 {result['result'].strip()}")
    sources = set(os.path.basename(d.metadata["source"]) for d in result["source_documents"])
    print(f"📄 Sources: {', '.join(sources)}")


# ─────────────────────────────────────────────
# STEP 6: CONVERSATIONAL CHAIN WITH MEMORY
# ─────────────────────────────────────────────
# ConversationBufferMemory stores every message exchanged.
# ConversationalRetrievalChain auto-rephrases follow-up questions
# into standalone questions before hitting the retriever.
#
# Example:
#   Turn 1: "How many sick leave days do I get?"   → 12 days
#   Turn 2: "Do I need a certificate?"              → chain rephrases to
#            "Do employees need a medical certificate for sick leave?"
#            before querying FAISS — so retrieval still works.

print("\n" + "=" * 60)
print("STEP 6: Conversational RAG chain with memory...")
print("=" * 60)

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True,
    output_key="answer",
)

conv_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=memory,
    return_source_documents=True,
    verbose=False,
)

conversation = [
    "How many sick leave days do employees get per year?",
    "What document do I need if I'm sick for more than 3 days?",  # follow-up
    "What about maternity leave — how long is it?",               # another follow-up
]

print("\n--- Multi-turn conversation test ---")
for turn, question in enumerate(conversation, 1):
    print(f"\n[Turn {turn}] 👤 {question}")
    result = conv_chain.invoke({"question": question})
    print(f"           🤖 {result['answer'].strip()}")

print("\n--- Memory buffer ---")
for msg in memory.chat_memory.messages:
    role = "User" if msg.type == "human" else "Bot "
    print(f"  [{role}]: {msg.content[:90]}...")


# ─────────────────────────────────────────────
# STEP 7: RETRIEVAL QUALITY EXPERIMENT
# ─────────────────────────────────────────────
# Compare how k (number of retrieved chunks) affects answer completeness.
# More chunks = more context = potentially better answers,
# but too many chunks can overwhelm the prompt or introduce noise.

print("\n" + "=" * 60)
print("STEP 7: k-value experiment...")
print("=" * 60)

exp_query = "What are all the data classification levels?"

print(f"\nQuery: '{exp_query}'")
for k in [1, 2, 3]:
    exp_retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    docs = exp_retriever.invoke(exp_query)
    total_chars = sum(len(d.page_content) for d in docs)
    print(f"\n  k={k} → {len(docs)} chunk(s), {total_chars} chars of context")
    
    exp_chain = RetrievalQA.from_chain_type(
        llm=llm, chain_type="stuff",
        retriever=exp_retriever,
        chain_type_kwargs={"prompt": RAG_PROMPT},
    )
    answer = exp_chain.invoke({"query": exp_query})["result"].strip()
    print(f"  Answer: {answer[:200]}")

print("\n" + "=" * 60)
print("🎉 Day 2 Complete!")
print("   ✅ Full RAG chain with Groq (fast!)")
print("   ✅ MMR retrieval with source attribution")
print("   ✅ Multi-turn conversational memory")
print("   ✅ Prompt engineering for grounded answers")
print("\n   Next → Day 3: LangChain Agent with tool-calling")
print("=" * 60)
