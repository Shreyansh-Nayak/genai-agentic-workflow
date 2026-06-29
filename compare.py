"""
RAG vs Fine-Tuned Model — Side by Side Comparison
====================================================
Runs the same question through two pipelines:
  1. RAG chain  (Day 2) — FAISS retrieval + Groq LLM
  2. Fine-tuned (Day 4) — TinyLlama + LoRA adapter (no retrieval)

This shows you exactly what fine-tuning adds vs what RAG adds.

Run:
  python compare.py
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")

import torch
from dotenv import load_dotenv

# ── RAG imports ──────────────────────────────────────────────────────
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# ── Fine-tuned model imports ─────────────────────────────────────────
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from peft import PeftModel

load_dotenv()

GROQ_API_KEY  = os.getenv("GROQ_API_KEY")
FAISS_PATH    = "day1/faiss_index"
ADAPTER_PATH  = "../day5/day4_lora_adapter"
BASE_MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

SEPARATOR = "─" * 65


# ════════════════════════════════════════════════════════════════════
# SETUP — RAG CHAIN
# ════════════════════════════════════════════════════════════════════

def load_rag_chain():
    print("Loading RAG chain (FAISS + Groq)...")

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
        temperature=0.1,
        max_tokens=300,
    )
    prompt = PromptTemplate(
        template="""Use ONLY the context below to answer the question.
If not found, say "Not found in documents."

Context: {context}
Question: {question}
Answer:""",
        input_variables=["context", "question"],
    )
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 3, "fetch_k": 10},
        ),
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )
    print("✅ RAG chain ready")
    return chain


# ════════════════════════════════════════════════════════════════════
# SETUP — FINE-TUNED MODEL
# ════════════════════════════════════════════════════════════════════

def load_finetuned_model():
    print("Loading fine-tuned TinyLlama + LoRA adapter...")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float32,
        device_map=None,
        low_cpu_mem_usage=True,
    )

    if os.path.exists(ADAPTER_PATH):
        model = PeftModel.from_pretrained(base, ADAPTER_PATH, device_map=None)
        print(f"   LoRA adapter loaded from: {ADAPTER_PATH}")
    else:
        model = base
        print(f"   ⚠️  No adapter found at {ADAPTER_PATH} — using base model")

    model = model.to(DEVICE)
    model.config.use_cache = True
    model.eval()

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device=0 if DEVICE == "cuda" else -1,
    )
    print("✅ Fine-tuned model ready")
    return pipe, tokenizer, os.path.exists(ADAPTER_PATH)


# ════════════════════════════════════════════════════════════════════
# INFERENCE HELPERS
# ════════════════════════════════════════════════════════════════════

def ask_rag(chain, question):
    """Run question through the RAG chain and return answer + metadata."""
    t0 = time.perf_counter()
    result = chain.invoke({"query": question})
    latency = (time.perf_counter() - t0) * 1000

    answer  = result["result"].strip()
    sources = list(set(
        os.path.basename(d.metadata["source"])
        for d in result.get("source_documents", [])
    ))
    return {
        "answer"    : answer,
        "latency_ms": round(latency),
        "sources"   : sources,
        "method"    : "RAG (FAISS + Groq Llama-3.3-70B)",
    }


def ask_finetuned(pipe, tokenizer, question, max_new_tokens=150):
    """Run question through the fine-tuned TinyLlama and return answer."""
    prompt = (
        "<|system|>\nYou are a helpful HR and IT assistant for Acme Corp. "
        "Answer accurately based on company policy.</s>\n"
        f"<|user|>\n{question}</s>\n"
        "<|assistant|>\n"
    )
    t0 = time.perf_counter()
    output = pipe(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    latency = (time.perf_counter() - t0) * 1000
    answer  = output[0]["generated_text"][len(prompt):].strip()

    return {
        "answer"    : answer,
        "latency_ms": round(latency),
        "sources"   : ["LoRA adapter weights (parametric memory)"],
        "method"    : "Fine-tuned TinyLlama-1.1B + LoRA",
    }


# ════════════════════════════════════════════════════════════════════
# COMPARISON PRINTER
# ════════════════════════════════════════════════════════════════════

def compare(question, rag_chain, ft_pipe, ft_tok):
    print(f"\n{'═'*65}")
    print(f"  ❓ {question}")
    print(f"{'═'*65}")

    # Run both
    rag_result = ask_rag(rag_chain, question)
    ft_result  = ask_finetuned(ft_pipe, ft_tok, question)

    # Print RAG result
    print(f"\n{'🔍 RAG (retrieval-based)':-<65}")
    print(f"  Method  : {rag_result['method']}")
    print(f"  Latency : {rag_result['latency_ms']} ms")
    print(f"  Sources : {', '.join(rag_result['sources'])}")
    print(f"\n  Answer  :\n  {rag_result['answer']}")

    # Print fine-tuned result
    print(f"\n{'🧠 Fine-Tuned Model (parametric)':-<65}")
    print(f"  Method  : {ft_result['method']}")
    print(f"  Latency : {ft_result['latency_ms']} ms")
    print(f"  Sources : {ft_result['sources'][0]}")
    print(f"\n  Answer  :\n  {ft_result['answer'][:400]}")

    # Verdict
    print(f"\n{'  Analysis':-<65}")
    rag_len = len(rag_result["answer"].split())
    ft_len  = len(ft_result["answer"].split())
    print(f"  RAG answer length    : {rag_len} words")
    print(f"  Fine-tuned length    : {ft_len} words")

    # Check if fine-tuned answer contains key facts
    q_lower = question.lower()
    if "leave" in q_lower or "annual" in q_lower:
        has_fact = "18" in ft_result["answer"]
        print(f"  Fine-tuned knows '18 days'? : {'✅ Yes' if has_fact else '❌ No (hallucinated or missed)'}")
    elif "password" in q_lower:
        has_fact = "12" in ft_result["answer"]
        print(f"  Fine-tuned knows '12 chars'? : {'✅ Yes' if has_fact else '❌ No'}")
    elif "p1" in q_lower or "ticket" in q_lower:
        has_fact = "1" in ft_result["answer"] and "hour" in ft_result["answer"].lower()
        print(f"  Fine-tuned knows '1-hour SLA'? : {'✅ Yes' if has_fact else '❌ No'}")


# ════════════════════════════════════════════════════════════════════
# MAIN — RUN COMPARISONS
# ════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 65)
    print("  RAG vs Fine-Tuned Model — Side by Side Comparison")
    print(f"  Device: {DEVICE.upper()}")
    print("=" * 65)

    # Load both systems
    rag_chain         = load_rag_chain()
    ft_pipe, ft_tok, has_adapter = load_finetuned_model()

    if not has_adapter:
        print("\n⚠️  WARNING: Running with base TinyLlama (no LoRA adapter).")
        print("   Copy your day4_lora_adapter folder here and update ADAPTER_PATH.")
        print("   Continuing anyway so you can see base vs RAG...\n")

    # ── Test questions ──────────────────────────────────────────────
    # These cover questions the fine-tuned model was TRAINED on
    # so you can see whether it memorized the domain facts correctly.

    trained_questions = [
        "How many annual leave days do Acme Corp employees get?",
        "What is the minimum password length at Acme Corp?",
        "What is the SLA for a P1 support ticket?",
    ]

    # These are slightly rephrased / out-of-distribution
    # to test generalization of the fine-tuned model vs RAG.
    ood_questions = [
        "If I am sick for 4 days, what document must I submit?",
        "Can employees use Internet Explorer to access AcmeSuite?",
    ]

    print("\n" + "█" * 65)
    print("  PART 1 — Questions the fine-tuned model was TRAINED on")
    print("█" * 65)
    for q in trained_questions:
        compare(q, rag_chain, ft_pipe, ft_tok)

    print("\n" + "█" * 65)
    print("  PART 2 — Rephrased questions (tests generalization)")
    print("█" * 65)
    for q in ood_questions:
        compare(q, rag_chain, ft_pipe, ft_tok)

    # ── Interactive mode ────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  INTERACTIVE MODE — type your own questions")
    print("  Type 'quit' to exit")
    print("=" * 65 + "\n")

    while True:
        try:
            q = input("Your question: ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if q.lower() == "quit":
            break
        if q:
            compare(q, rag_chain, ft_pipe, ft_tok)
