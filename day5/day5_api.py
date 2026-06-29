"""
Day 5 — Inference Optimization & FastAPI Demo
==============================================
What we build today:
  1. Load the fine-tuned LoRA adapter from Day 4
  2. Apply inference optimizations:
       - torch.compile()        → kernel fusion (PyTorch 2.0+)
       - KV cache enabled       → faster autoregressive generation
       - Batched inference      → process multiple requests at once
       - Async request handling → non-blocking API with asyncio
  3. Wrap everything in a FastAPI app with clean endpoints
  4. Benchmark: measure tokens/sec and latency before/after optimizations

Run:
  pip install -r requirements.txt
  uvicorn day5_api:app --reload --port 8000

Then open: http://localhost:8000/docs  (auto Swagger UI)
"""

import os
import time
import asyncio
import warnings
from contextlib import asynccontextmanager
from typing import List, Optional
warnings.filterwarnings("ignore")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from peft import PeftModel
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

BASE_MODEL_ID  = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ADAPTER_PATH   = "./day4_lora_adapter"   # copy from Day 4 output here
USE_LORA       = os.path.exists(ADAPTER_PATH)
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE          = torch.float16 if DEVICE == "cuda" else torch.float32

print(f"Device : {DEVICE}")
print(f"LoRA   : {'enabled — ' + ADAPTER_PATH if USE_LORA else 'disabled (base model only)'}")


# ─────────────────────────────────────────────
# MODEL LOADER  (runs once at startup)
# ─────────────────────────────────────────────

class ModelManager:
    """Singleton that holds the model and tokenizer."""

    def __init__(self):
        self.model     = None
        self.tokenizer = None
        self.pipe      = None
        self._lock     = asyncio.Lock()   # prevent concurrent loads
        self.stats     = {
            "total_requests"  : 0,
            "total_tokens"    : 0,
            "total_latency_ms": 0.0,
        }

    def load(self):
        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
        self.tokenizer.pad_token    = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"   # left-pad for batched generation

        print("Loading model...")
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            torch_dtype=DTYPE,
            device_map="auto",
        )

        if USE_LORA:
            print("Applying LoRA adapter...")
            self.model = PeftModel.from_pretrained(base, ADAPTER_PATH)
        else:
            self.model = base

        # ── Optimization 1: enable KV cache ──────────────────────────
        # During autoregressive generation, the model recomputes attention
        # keys and values for ALL previous tokens on every step.
        # KV cache stores them so each step only processes the new token.
        # Speedup: ~2–4x on longer outputs.
        self.model.config.use_cache = True

        # ── Optimization 2: eval mode + no grad ──────────────────────
        # Disables dropout and gradient tracking — not needed at inference.
        self.model.eval()
        torch._C._set_grad_enabled(False)

        # ── Optimization 3: torch.compile (PyTorch 2.0+) ─────────────
        # Fuses kernels and optimises the compute graph.
        # First inference is slow (compilation); subsequent ones are faster.
        # Skip on CPU — compile overhead isn't worth it without GPU.
        if DEVICE == "cuda" and hasattr(torch, "compile"):
            print("Applying torch.compile()...")
            self.model = torch.compile(self.model, mode="reduce-overhead")

        # ── Optimization 4: HuggingFace pipeline ─────────────────────
        # Bundles tokenization + generation + decoding into one call.
        # Handles batching automatically.
        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device_map="auto",
        )

        print("✅ Model ready")

    def format_prompt(self, question: str) -> str:
        return (
            "<|system|>\nYou are a helpful HR and IT assistant for Acme Corp. "
            "Answer accurately based on company policy.</s>\n"
            f"<|user|>\n{question}</s>\n"
            "<|assistant|>\n"
        )

    def generate_single(self, question: str, max_new_tokens: int = 200) -> dict:
        """Single-request inference with latency measurement."""
        prompt = self.format_prompt(question)
        t0 = time.perf_counter()

        output = self.pipe(
            prompt,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        latency_ms = (time.perf_counter() - t0) * 1000
        full_text  = output[0]["generated_text"]
        answer     = full_text[len(prompt):].strip()
        tokens_out = len(self.tokenizer.encode(answer))

        # Update stats
        self.stats["total_requests"]   += 1
        self.stats["total_tokens"]     += tokens_out
        self.stats["total_latency_ms"] += latency_ms

        return {
            "answer"    : answer,
            "latency_ms": round(latency_ms, 1),
            "tokens"    : tokens_out,
            "tokens_per_sec": round(tokens_out / (latency_ms / 1000), 1),
        }

    def generate_batch(self, questions: List[str], max_new_tokens: int = 200) -> List[dict]:
        """
        Batched inference — process multiple questions in one forward pass.
        More GPU-efficient than calling generate_single() in a loop.
        """
        prompts = [self.format_prompt(q) for q in questions]
        t0 = time.perf_counter()

        outputs = self.pipe(
            prompts,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            batch_size=len(prompts),
        )

        latency_ms = (time.perf_counter() - t0) * 1000

        results = []
        for i, (prompt, output) in enumerate(zip(prompts, outputs)):
            answer     = output[0]["generated_text"][len(prompt):].strip()
            tokens_out = len(self.tokenizer.encode(answer))
            results.append({
                "question"  : questions[i],
                "answer"    : answer,
                "tokens"    : tokens_out,
            })

        total_tokens = sum(r["tokens"] for r in results)
        return {
            "results"          : results,
            "batch_size"       : len(questions),
            "total_latency_ms" : round(latency_ms, 1),
            "total_tokens"     : total_tokens,
            "tokens_per_sec"   : round(total_tokens / (latency_ms / 1000), 1),
            "avg_latency_ms"   : round(latency_ms / len(questions), 1),
        }


# Global model manager instance
manager = ModelManager()


# ─────────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, clean up on shutdown."""
    manager.load()
    yield
    print("Shutting down...")

app = FastAPI(
    title="Acme Corp RAG + LoRA API",
    description="GenAI Agentic Workflow — Day 5 Demo",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# REQUEST / RESPONSE SCHEMAS (Pydantic)
# ─────────────────────────────────────────────

class QuestionRequest(BaseModel):
    question: str = Field(..., example="What is the SLA for a P1 support ticket?")
    max_tokens: Optional[int] = Field(200, ge=10, le=512)

class BatchRequest(BaseModel):
    questions: List[str] = Field(..., min_items=1, max_items=8)
    max_tokens: Optional[int] = Field(200, ge=10, le=512)

class BenchmarkRequest(BaseModel):
    question: str = Field(..., example="What is the leave policy?")
    runs: Optional[int] = Field(3, ge=1, le=10)


# ─────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    return {
        "status" : "running",
        "model"  : BASE_MODEL_ID,
        "lora"   : USE_LORA,
        "device" : DEVICE,
    }


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok", "device": DEVICE, "model_loaded": manager.model is not None}


@app.post("/ask", tags=["Inference"])
async def ask(req: QuestionRequest):
    """
    Single question → answer.
    Runs asynchronously so the server stays responsive to other requests.
    """
    if not manager.model:
        raise HTTPException(503, "Model not loaded yet")

    # run_in_executor prevents the blocking generate() call from
    # freezing the async event loop — other requests can still be handled
    loop   = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        lambda: manager.generate_single(req.question, req.max_tokens)
    )
    return {"question": req.question, **result}


@app.post("/ask/batch", tags=["Inference"])
async def ask_batch(req: BatchRequest):
    """
    Multiple questions processed in one batched forward pass.
    More efficient than calling /ask N times.
    """
    if not manager.model:
        raise HTTPException(503, "Model not loaded yet")

    loop   = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        lambda: manager.generate_batch(req.questions, req.max_tokens)
    )
    return result


@app.post("/benchmark", tags=["Optimization"])
async def benchmark(req: BenchmarkRequest):
    """
    Run the same question N times and report latency statistics.
    Use this to measure inference speed and tokens/sec.
    """
    if not manager.model:
        raise HTTPException(503, "Model not loaded yet")

    latencies  = []
    tps_values = []

    for i in range(req.runs):
        loop   = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: manager.generate_single(req.question, 100)
        )
        latencies.append(result["latency_ms"])
        tps_values.append(result["tokens_per_sec"])

    return {
        "question"        : req.question,
        "runs"            : req.runs,
        "latency_ms"      : {
            "min" : round(min(latencies), 1),
            "max" : round(max(latencies), 1),
            "avg" : round(sum(latencies) / len(latencies), 1),
        },
        "tokens_per_sec"  : {
            "min" : round(min(tps_values), 1),
            "max" : round(max(tps_values), 1),
            "avg" : round(sum(tps_values) / len(tps_values), 1),
        },
        "device"          : DEVICE,
    }


@app.get("/stats", tags=["Optimization"])
def stats():
    """Cumulative inference statistics since server started."""
    s = manager.stats
    avg_latency = (
        s["total_latency_ms"] / s["total_requests"]
        if s["total_requests"] > 0 else 0
    )
    avg_tps = (
        s["total_tokens"] / (s["total_latency_ms"] / 1000)
        if s["total_latency_ms"] > 0 else 0
    )
    return {
        "total_requests"    : s["total_requests"],
        "total_tokens"      : s["total_tokens"],
        "avg_latency_ms"    : round(avg_latency, 1),
        "avg_tokens_per_sec": round(avg_tps, 1),
        "device"            : DEVICE,
        "lora_enabled"      : USE_LORA,
    }


@app.get("/optimizations", tags=["Optimization"])
def optimizations():
    """List all inference optimizations applied and their expected impact."""
    return {
        "optimizations": [
            {
                "name"   : "KV Cache",
                "status" : "enabled",
                "impact" : "2–4x speedup on long outputs — avoids recomputing attention for previous tokens",
            },
            {
                "name"   : "float16 (fp16)",
                "status" : "enabled" if DTYPE == torch.float16 else "disabled (CPU)",
                "impact" : "2x memory reduction vs float32, faster GPU math",
            },
            {
                "name"   : "torch.compile",
                "status" : "enabled" if DEVICE == "cuda" else "skipped (CPU)",
                "impact" : "10–30% speedup after first inference via kernel fusion",
            },
            {
                "name"   : "Async inference (run_in_executor)",
                "status" : "enabled",
                "impact" : "Server remains responsive under concurrent requests",
            },
            {
                "name"   : "Batched inference",
                "status" : "enabled via /ask/batch",
                "impact" : "Higher GPU utilisation — process N questions in one forward pass",
            },
            {
                "name"   : "LoRA adapter",
                "status" : "enabled" if USE_LORA else "disabled (base model)",
                "impact" : "Domain-specific fine-tuning with <1% trainable params overhead",
            },
        ]
    }
