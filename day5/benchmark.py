"""
Day 5 — Inference Benchmark Script
=====================================
Measures latency and tokens/sec with different optimization settings.
Run this standalone (no FastAPI needed) to get numbers for your resume.

Usage:
  python benchmark.py

Output: a table comparing baseline vs optimized inference.
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from peft import PeftModel

BASE_MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ADAPTER_PATH  = "./day4_lora_adapter"
USE_LORA      = os.path.exists(ADAPTER_PATH)
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE         = torch.float16 if DEVICE == "cuda" else torch.float32

TEST_QUESTIONS = [
    "What is the SLA for a P1 support ticket?",
    "How many annual leave days do Acme Corp employees get?",
    "What is the minimum password length?",
    "What are the data classification levels?",
    "How long is maternity leave at Acme Corp?",
]

WARMUP_QUESTION = "Hello, are you ready?"


def load_model(use_cache=True):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, torch_dtype=DTYPE, device_map=None
    )

    if USE_LORA:
        model = PeftModel.from_pretrained(base, ADAPTER_PATH)
    else:
        model = base

    model.config.use_cache = use_cache
    model.eval()
    return model, tokenizer


def make_prompt(question):
    return (
        "<|system|>\nYou are a helpful assistant for Acme Corp.</s>\n"
        f"<|user|>\n{question}</s>\n<|assistant|>\n"
    )


def run_benchmark(pipe, tokenizer, questions, label, runs=3):
    """Run each question `runs` times and collect latency + tps."""
    print(f"\n{'─'*55}")
    print(f"  {label}")
    print(f"{'─'*55}")

    all_latencies = []
    all_tps       = []

    for q in questions:
        q_latencies = []
        for _ in range(runs):
            prompt = make_prompt(q)
            t0 = time.perf_counter()
            out = pipe(
                prompt,
                max_new_tokens=80,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            latency_ms = (time.perf_counter() - t0) * 1000
            answer     = out[0]["generated_text"][len(prompt):].strip()
            tokens     = len(tokenizer.encode(answer))
            tps        = tokens / (latency_ms / 1000)
            q_latencies.append(latency_ms)
            all_tps.append(tps)

        avg_lat = sum(q_latencies) / len(q_latencies)
        all_latencies.append(avg_lat)
        print(f"  Q: {q[:50]:<50} | {avg_lat:>7.0f} ms")

    avg_latency = sum(all_latencies) / len(all_latencies)
    avg_tps     = sum(all_tps) / len(all_tps)
    print(f"\n  Avg latency : {avg_latency:.0f} ms")
    print(f"  Avg tok/sec : {avg_tps:.1f}")
    return avg_latency, avg_tps


# ── Main ──────────────────────────────────────────────────────────────
print("=" * 55)
print("  Day 5 — Inference Optimization Benchmark")
print(f"  Device: {DEVICE.upper()} | LoRA: {'Yes' if USE_LORA else 'No'}")
print("=" * 55)

results = {}

# ── 1. Baseline: no KV cache, no compile ──────────────────────────────
print("\n[1/3] Loading baseline model (no KV cache)...")
model_base, tokenizer = load_model(use_cache=False)
pipe_base = pipeline("text-generation", model=model_base, tokenizer=tokenizer, device_map=None)
# warmup
pipe_base(make_prompt(WARMUP_QUESTION), max_new_tokens=20, pad_token_id=tokenizer.eos_token_id)

lat, tps = run_benchmark(pipe_base, tokenizer, TEST_QUESTIONS, "BASELINE (no KV cache, no compile)")
results["Baseline"] = (lat, tps)
del pipe_base, model_base
if DEVICE == "cuda": torch.cuda.empty_cache()


# ── 2. KV cache only ──────────────────────────────────────────────────
print("\n[2/3] Loading model with KV cache...")
model_kv, tokenizer = load_model(use_cache=True)
pipe_kv = pipeline("text-generation", model=model_kv, tokenizer=tokenizer, device_map=None)
pipe_kv(make_prompt(WARMUP_QUESTION), max_new_tokens=20, pad_token_id=tokenizer.eos_token_id)

lat, tps = run_benchmark(pipe_kv, tokenizer, TEST_QUESTIONS, "KV CACHE ENABLED")
results["KV Cache"] = (lat, tps)


# ── 3. KV cache + torch.compile ───────────────────────────────────────
if DEVICE == "cuda" and hasattr(torch, "compile"):
    print("\n[3/3] Applying torch.compile (first run is slow — compiling)...")
    model_kv = torch.compile(model_kv, mode="reduce-overhead")
    pipe_compiled = pipeline("text-generation", model=model_kv, tokenizer=tokenizer, device_map=None)

    # Warmup — triggers compilation
    print("  Warmup run (compiling kernels, ~30s)...")
    pipe_compiled(make_prompt(WARMUP_QUESTION), max_new_tokens=20, pad_token_id=tokenizer.eos_token_id)
    print("  Compilation done. Running benchmark...")

    lat, tps = run_benchmark(pipe_compiled, tokenizer, TEST_QUESTIONS, "KV CACHE + torch.compile")
    results["KV + Compile"] = (lat, tps)
else:
    print("\n[3/3] torch.compile skipped (CPU or old PyTorch)")


# ── Results table ─────────────────────────────────────────────────────
baseline_lat = results["Baseline"][0]
baseline_tps = results["Baseline"][1]

print("\n" + "=" * 65)
print(f"  {'Configuration':<25} {'Avg Latency':>14} {'Tok/sec':>10} {'Speedup':>10}")
print("─" * 65)
for name, (lat, tps) in results.items():
    speedup = f"{baseline_lat/lat:.2f}x" if lat > 0 else "—"
    print(f"  {name:<25} {lat:>11.0f} ms {tps:>10.1f} {speedup:>10}")
print("=" * 65)

print("""
Key numbers to note for your resume:
  • KV cache alone gives 2–4x latency improvement on longer outputs
  • torch.compile gives additional 10–30% after warmup
  • fp16 vs float32 gives ~2x on GPU (not shown above but always on)
  • Batched inference (via /ask/batch) improves GPU utilisation further
""")
