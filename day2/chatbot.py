"""
Day 2 BONUS — Interactive RAG Chatbot using Groq
=================================================
Live chat with your Acme Corp documents.
Groq makes responses near-instant compared to HuggingFace.

Commands:
  'quit'    → exit
  'clear'   → reset memory
  'sources' → show chunks retrieved for the last answer
"""

import os
import sys
from dotenv import load_dotenv

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY or GROQ_API_KEY == "gsk_your_key_here":
    print("❌ GROQ_API_KEY not set in .env file.")
    print("   Get a free key at: https://console.groq.com")
    sys.exit(1)

# ── Setup ────────────────────────────────────────────────────
print("🔧 Loading chatbot...")

FAISS_PATH = "../day1/faiss_index"
if not os.path.exists(FAISS_PATH):
    FAISS_PATH = "faiss_index"
if not os.path.exists(FAISS_PATH):
    print("❌ FAISS index not found. Run Day 1 script first.")
    sys.exit(1)

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

vectorstore = FAISS.load_local(
    FAISS_PATH, embeddings, allow_dangerous_deserialization=True
)

llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model_name="llama-3.1-8b-instant",
    temperature=0.2,
    max_tokens=512,
)

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True,
    output_key="answer",
)

chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 3, "fetch_k": 10},
    ),
    memory=memory,
    return_source_documents=True,
)

# ── Chat loop ─────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  🤖  Acme Corp RAG Chatbot  |  Powered by Groq + Llama 3.1")
print("=" * 55)
print("  Type your question and press Enter.")
print("  Commands: 'quit' | 'clear' | 'sources'")
print("=" * 55 + "\n")

last_sources = []

while True:
    try:
        user_input = input("You: ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")
        break

    if not user_input:
        continue

    if user_input.lower() == "quit":
        print("Goodbye!")
        break

    if user_input.lower() == "clear":
        memory.clear()
        last_sources = []
        print("🗑️  Memory cleared.\n")
        continue

    if user_input.lower() == "sources":
        if last_sources:
            print("\n📄 Chunks retrieved for last answer:")
            for i, doc in enumerate(last_sources, 1):
                src = os.path.basename(doc.metadata["source"])
                print(f"  [{i}] {src}:\n      {doc.page_content[:250].strip()}...\n")
        else:
            print("No sources yet — ask a question first.\n")
        continue

    result = chain.invoke({"question": user_input})
    answer = result["answer"].strip()
    last_sources = result.get("source_documents", [])

    src_names = set(os.path.basename(d.metadata["source"]) for d in last_sources)
    print(f"\n🤖 Bot: {answer}")
    print(f"   📄 ({', '.join(src_names)} — type 'sources' for details)\n")
