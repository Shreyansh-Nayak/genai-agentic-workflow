# GenAI Agentic Workflow — LLM Orchestration & RAG Pipeline

## Stack
Python · LangChain · Groq · FAISS · HuggingFace · LoRA/PEFT · FastAPI · Gradio

## Architecture for RAG based system
Documents → FAISS Index → RAG Retriever → LangChain Agent → Tools → LLM → Response

## Architecture — Full Project Comparator (Days 1–5)

```
Documents (Day 1)
    │
    ▼
FAISS Vector Index ──────────────────────────┐
    │                                         │
    ▼                                         ▼
Retriever (MMR)                         LoRA Fine-tuned
    │                                    TinyLlama-1.1B
    ▼                                         │
LangChain Agent ◄── Tools ──────────────────►│
  (ReAct loop)    • RAG search               │
                  • Calculator               │
                  • HR API mock              │
                  • Leave balance            │
                    │                        │
                    ▼                        ▼
               FastAPI / Gradio (Day 5)
                    │
                    ▼
              User Response
         (with latency metrics)
```
## Key numbers for your project
- KV cache: 2–4x latency improvement
- fp16: 2x VRAM reduction vs float32
- torch.compile: 10–30% throughput gain
- LoRA: <1% trainable parameters, ~10 MB adapter vs 2.2 GB model
- Async API: handles concurrent requests without blocking

## Project structure
- Day 1: Document ingestion, chunking, FAISS indexing
- Day 2: Full RAG chain with Groq LLM + conversation memory
- Day 3: ReAct agent with 5 tools (RAG, calculator, HR API, leave balance, policy)
- Day 4: LoRA fine-tuning of TinyLlama-1.1B on domain Q&A data
- Day 5: FastAPI serving + async inference + Gradio demo

## Setup
pip install -r requirements.txt
cp .env.example .env  # add your GROQ_API_KEY

## Run
python day1/day1_rag_index.py   # build FAISS index
python day2/day2_rag_chain.py   # RAG Q&A
python day3/day3_agent.py       # agentic workflow
python compare_ui.py            # RAG vs fine-tuned comparison
"@

