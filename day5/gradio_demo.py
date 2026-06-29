"""
Day 5 BONUS — Gradio Demo UI (CPU/Windows Fixed)
=================================================
Run:
  python gradio_demo.py
Then open: http://localhost:7860
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")

import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from peft import PeftModel

BASE_MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ADAPTER_PATH  = "./day4_lora_adapter"
USE_LORA      = os.path.exists(ADAPTER_PATH)
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Device: {DEVICE}")
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
tokenizer.pad_token    = tokenizer.eos_token
tokenizer.padding_side = "left"

print("Loading base model (may take 1-2 min on CPU)...")
base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    torch_dtype=torch.float32,
    device_map=None,           # KEY FIX: no auto offload
    low_cpu_mem_usage=True,
)

if USE_LORA:
    print(f"Applying LoRA adapter from {ADAPTER_PATH}...")
    model = PeftModel.from_pretrained(
        base,
        ADAPTER_PATH,
        device_map=None,       # KEY FIX: keep on CPU
    )
else:
    print("No adapter found — using base model")
    model = base

model = model.to(DEVICE)
model.config.use_cache = True
model.eval()

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    device=0 if DEVICE == "cuda" else -1,
)
print("✅ Model ready")


def answer_question(question, max_tokens, history):
    if not question.strip():
        return history, history, ""

    prompt = (
        "<|system|>\nYou are a helpful HR and IT assistant for Acme Corp. "
        "Answer accurately based on company policy.</s>\n"
        f"<|user|>\n{question}</s>\n"
        "<|assistant|>\n"
    )

    t0 = time.perf_counter()
    output = pipe(
        prompt,
        max_new_tokens=int(max_tokens),
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    latency = (time.perf_counter() - t0) * 1000
    answer     = output[0]["generated_text"][len(prompt):].strip()
    tokens_out = len(tokenizer.encode(answer))
    tps        = tokens_out / (latency / 1000)

    meta = f"\n\n_⚡ {latency:.0f}ms · {tokens_out} tokens · {tps:.1f} tok/s · {'LoRA' if USE_LORA else 'Base'} · {DEVICE.upper()}_"
    history.append((question, answer + meta))
    return history, history, ""


EXAMPLES = [
    "What is the SLA for a P1 support ticket?",
    "How many annual leave days do employees get?",
    "What is the minimum password length?",
    "What are the four data classification levels?",
    "Can I work from home every day?",
    "What happens if my performance rating is below 2 for two cycles?",
]

with gr.Blocks(title="Acme Corp AI Assistant", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🤖 Acme Corp AI Assistant
    **Powered by TinyLlama-1.1B + LoRA (Day 4) + optimizations (Day 5)**
    Ask anything about Acme Corp HR, IT, or product policies.
    """)

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=420, label="Chat")
            with gr.Row():
                question_box = gr.Textbox(
                    placeholder="Ask about leave, passwords, support tickets...",
                    label="Your question",
                    scale=4,
                )
                send_btn = gr.Button("Ask", variant="primary", scale=1)
            max_tokens = gr.Slider(50, 300, value=150, step=10, label="Max tokens")

        with gr.Column(scale=1):
            gr.Markdown("### 💡 Try these")
            for ex in EXAMPLES:
                gr.Button(ex, size="sm").click(fn=lambda q=ex: q, outputs=question_box)
            gr.Markdown(f"""
            ### ⚙️ Model info
            - **Model**: TinyLlama-1.1B
            - **LoRA**: {"✅ Enabled" if USE_LORA else "❌ Base only"}
            - **Device**: {DEVICE.upper()}
            - **Note**: CPU inference ~30–60s per response
            """)

    state = gr.State([])
    send_btn.click(fn=answer_question, inputs=[question_box, max_tokens, state], outputs=[chatbot, state, question_box])
    question_box.submit(fn=answer_question, inputs=[question_box, max_tokens, state], outputs=[chatbot, state, question_box])

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True,
        quiet=False,
    )