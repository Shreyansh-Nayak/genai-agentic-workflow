"""
Day 5 BONUS — Gradio Demo (Groq-powered, instant responses)
=============================================================
Uses Groq API instead of local TinyLlama — same UI, 100x faster.
Groq runs Llama 3.1 on their servers at 300+ tokens/sec.

Run:
  python gradio_demo_groq.py
Then open: http://127.0.0.1:7860
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")

import gradio as gr
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
FAISS_PATH   = "../day1/faiss_index"

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not set — add it to your .env file")

# ── Load RAG chain (fast — no big model download) ─────────────────
print("Loading embeddings...")
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

print("Loading FAISS index...")
vectorstore = FAISS.load_local(
    FAISS_PATH, embeddings, allow_dangerous_deserialization=True
)

print("Connecting to Groq...")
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

print("✅ Ready — using Groq (Llama 3.1 70B)")


# ── Inference ─────────────────────────────────────────────────────
def answer_question(question, history):
    if not question.strip():
        return history, history, ""

    t0 = time.perf_counter()
    result = chain.invoke({"question": question})
    latency = (time.perf_counter() - t0) * 1000

    answer  = result["answer"].strip()
    sources = set(
        os.path.basename(d.metadata["source"])
        for d in result.get("source_documents", [])
    )
    src_str  = ", ".join(sources) if sources else "general"
    meta     = f"\n\n_⚡ {latency:.0f}ms · Groq Llama 3.1 70B · Sources: {src_str}_"

    history.append((question, answer + meta))
    return history, history, ""

def clear_memory():
    memory.clear()
    return [], [], ""


# ── Gradio UI ─────────────────────────────────────────────────────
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
    **RAG Pipeline (Day 2) + Groq Llama 3.1 70B — instant responses**
    Ask anything about Acme Corp HR, IT, or product policies.
    """)

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=450, label="Chat")
            with gr.Row():
                question_box = gr.Textbox(
                    placeholder="Ask about leave, passwords, support tickets...",
                    label="Your question",
                    scale=4,
                )
                send_btn  = gr.Button("Ask ➤", variant="primary", scale=1)
            clear_btn = gr.Button("🗑️ Clear memory", size="sm")

        with gr.Column(scale=1):
            gr.Markdown("### 💡 Try these")
            for ex in EXAMPLES:
                gr.Button(ex, size="sm").click(
                    fn=lambda q=ex: q,
                    outputs=question_box,
                )
            gr.Markdown("""
            ### ⚙️ Stack
            - **LLM**: Groq Llama 3.1 70B
            - **Retrieval**: FAISS + MiniLM
            - **Memory**: ConversationBuffer
            - **Speed**: ~1 sec/response ⚡
            """)

    state = gr.State([])

    send_btn.click(
        fn=answer_question,
        inputs=[question_box, state],
        outputs=[chatbot, state, question_box],
    )
    question_box.submit(
        fn=answer_question,
        inputs=[question_box, state],
        outputs=[chatbot, state, question_box],
    )
    clear_btn.click(
        fn=clear_memory,
        outputs=[chatbot, state, question_box],
    )

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True,
    )
