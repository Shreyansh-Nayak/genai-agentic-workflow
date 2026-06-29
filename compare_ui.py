"""
Gradio UI — RAG vs Fine-Tuned Side by Side
===========================================
Run:
  python compare_ui.py
Open: http://127.0.0.1:7860
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")

import torch
import gradio as gr
from dotenv import load_dotenv

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from peft import PeftModel

load_dotenv()

GROQ_API_KEY  = os.getenv("GROQ_API_KEY")
FAISS_PATH    = "day1/faiss_index"
ADAPTER_PATH  = "../day5/day4_lora_adapter"
BASE_MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"


# ── Load RAG ─────────────────────────────────────────────────────────
print("Loading RAG chain...")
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
rag_prompt = PromptTemplate(
    template="""Use ONLY the context below to answer the question.
If not found, say "Not found in documents."

Context: {context}
Question: {question}
Answer:""",
    input_variables=["context", "question"],
)
rag_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 3, "fetch_k": 10}),
    return_source_documents=True,
    chain_type_kwargs={"prompt": rag_prompt},
)
print("✅ RAG ready")

# ── Load fine-tuned model ─────────────────────────────────────────────
print("Loading fine-tuned model (slow on CPU)...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
tokenizer.pad_token    = tokenizer.eos_token
tokenizer.padding_side = "left"

base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID, torch_dtype=torch.float32, device_map=None, low_cpu_mem_usage=True
)
if os.path.exists(ADAPTER_PATH):
    ft_model = PeftModel.from_pretrained(base, ADAPTER_PATH, device_map=None)
    adapter_status = "LoRA adapter loaded ✅"
else:
    ft_model = base
    adapter_status = "Base model only (no adapter found) ⚠️"

ft_model = ft_model.to(DEVICE)
ft_model.config.use_cache = True
ft_model.eval()

ft_pipe = pipeline(
    "text-generation", model=ft_model, tokenizer=tokenizer,
    device=0 if DEVICE == "cuda" else -1,
)
print(f"✅ Fine-tuned model ready — {adapter_status}")


# ── Inference ─────────────────────────────────────────────────────────
def run_comparison(question, max_ft_tokens):
    if not question.strip():
        return "", "", "", ""

    # RAG
    t0 = time.perf_counter()
    rag_result = rag_chain.invoke({"query": question})
    rag_latency = round((time.perf_counter() - t0) * 1000)
    rag_answer  = rag_result["result"].strip()
    rag_sources = ", ".join(set(
        os.path.basename(d.metadata["source"])
        for d in rag_result.get("source_documents", [])
    ))

    # Fine-tuned
    prompt = (
        "<|system|>\nYou are a helpful HR and IT assistant for Acme Corp. "
        "Answer accurately based on company policy.</s>\n"
        f"<|user|>\n{question}</s>\n<|assistant|>\n"
    )
    t0 = time.perf_counter()
    ft_output  = ft_pipe(
        prompt, max_new_tokens=int(max_ft_tokens), do_sample=False,
        pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id,
    )
    ft_latency = round((time.perf_counter() - t0) * 1000)
    ft_answer  = ft_output[0]["generated_text"][len(prompt):].strip()

    rag_out = f"⏱ {rag_latency}ms | Sources: {rag_sources}\n\n{rag_answer}"
    ft_out  = f"⏱ {ft_latency}ms | {adapter_status}\n\n{ft_answer}"

    # Verdict
    verdict = "📊 Analysis\n"
    verdict += f"RAG: {len(rag_answer.split())} words | Fine-tuned: {len(ft_answer.split())} words\n\n"
    verdict += "RAG retrieves from documents → always up-to-date if docs are updated\n"
    verdict += "Fine-tuned model uses weights → faster but frozen at training time\n\n"

    # Check key facts
    checks = []
    if any(k in question.lower() for k in ["leave", "annual"]):
        checks.append(f"Contains '18 days': RAG={'✅' if '18' in rag_answer else '❌'} | FT={'✅' if '18' in ft_answer else '❌'}")
    if "password" in question.lower():
        checks.append(f"Contains '12': RAG={'✅' if '12' in rag_answer else '❌'} | FT={'✅' if '12' in ft_answer else '❌'}")
    if "p1" in question.lower() or "ticket" in question.lower():
        checks.append(f"Contains '1-hour': RAG={'✅' if '1' in rag_answer and 'hour' in rag_answer.lower() else '❌'} | FT={'✅' if '1' in ft_answer and 'hour' in ft_answer.lower() else '❌'}")
    if checks:
        verdict += "Fact checks:\n" + "\n".join(checks)

    return rag_out, ft_out, verdict


# ── Gradio UI ─────────────────────────────────────────────────────────
EXAMPLES = [
    "How many annual leave days do Acme Corp employees get?",
    "What is the minimum password length?",
    "What is the SLA for a P1 support ticket?",
    "If I am sick for 4 days, what document must I submit?",
    "What are the data classification levels?",
    "Can I use Internet Explorer to access AcmeSuite?",
]

with gr.Blocks(title="RAG vs Fine-Tuned", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # ⚔️ RAG vs Fine-Tuned Model — Side by Side
    **Left**: RAG pipeline (FAISS retrieval + Groq Llama 3.3 70B)  
    **Right**: Fine-tuned TinyLlama 1.1B + LoRA adapter (Day 4)

    Ask the same question to both and compare accuracy, latency, and grounding.
    """)

    with gr.Row():
        question_box = gr.Textbox(
            placeholder="Ask about Acme Corp policies...",
            label="Question",
            scale=4,
        )
        ask_btn = gr.Button("Compare ➤", variant="primary", scale=1)

    max_tokens = gr.Slider(50, 250, value=120, step=10, label="Max tokens for fine-tuned model")

    with gr.Row():
        rag_out = gr.Textbox(
            label="🔍 RAG (retrieval-based)",
            lines=8,
            interactive=False,
        )
        ft_out = gr.Textbox(
            label="🧠 Fine-Tuned TinyLlama + LoRA",
            lines=8,
            interactive=False,
        )

    verdict_box = gr.Textbox(
        label="📊 Analysis",
        lines=5,
        interactive=False,
    )

    gr.Markdown("### 💡 Try these examples")
    with gr.Row():
        for ex in EXAMPLES[:3]:
            gr.Button(ex, size="sm").click(fn=lambda q=ex: q, outputs=question_box)
    with gr.Row():
        for ex in EXAMPLES[3:]:
            gr.Button(ex, size="sm").click(fn=lambda q=ex: q, outputs=question_box)

    gr.Markdown(f"""
    ### Key difference
    | | RAG | Fine-tuned |
    |---|---|---|
    | Knowledge source | Document retrieval | Model weights |
    | Update without retraining | ✅ Just update docs | ❌ Need to retrain |
    | Handles new questions | ✅ If docs cover it | ❌ Limited to training data |
    | Latency | Fast (API call) | Slow on CPU |
    | Grounding | Shows sources | No source citation |
    | {adapter_status} | — | — |
    """)

    ask_btn.click(
        fn=run_comparison,
        inputs=[question_box, max_tokens],
        outputs=[rag_out, ft_out, verdict_box],
    )
    question_box.submit(
        fn=run_comparison,
        inputs=[question_box, max_tokens],
        outputs=[rag_out, ft_out, verdict_box],
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, show_error=True)
