"""
tools.py — Custom Tools for the Acme Corp Agent
=================================================
Each tool is a Python function decorated with @tool.
The agent reads the docstring to decide WHEN to use it.
Write clear, specific docstrings — they are the tool's "instruction manual".

Tools defined here:
  1. rag_search          → searches company documents (FAISS + Groq)
  2. calculator          → evaluates math expressions safely
  3. get_employee_info   → mock HR API (employee lookup)
  4. check_leave_balance → mock leave balance API
  5. get_company_policy  → returns policy topic summaries
"""

import os
import ast
import operator
from dotenv import load_dotenv

from langchain.tools import tool
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()

# ── Shared setup (loaded once, reused across tools) ──────────────

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

_embeddings = None
_vectorstore = None
_qa_chain = None


def _get_qa_chain():
    """Lazy-load the RAG chain so it's only built when first needed."""
    global _embeddings, _vectorstore, _qa_chain
    if _qa_chain is not None:
        return _qa_chain

    FAISS_PATH = "../day1/faiss_index"
    if not os.path.exists(FAISS_PATH):
        FAISS_PATH = "faiss_index"

    _embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    _vectorstore = FAISS.load_local(
        FAISS_PATH, _embeddings, allow_dangerous_deserialization=True
    )

    llm = ChatGroq(
        api_key=GROQ_API_KEY,
        model_name="llama-3.1-70b-versatile",
        temperature=0.1,
        max_tokens=300,
    )

    prompt = PromptTemplate(
        template="""Use ONLY the context below to answer the question concisely.
If not found, say "Not found in documents."

Context: {context}
Question: {question}
Answer:""",
        input_variables=["context", "question"],
    )

    _qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=_vectorstore.as_retriever(search_kwargs={"k": 3}),
        chain_type_kwargs={"prompt": prompt},
    )
    return _qa_chain


# ── Mock HR database (stands in for a real API/database) ─────────

MOCK_EMPLOYEES = {
    "E001": {"name": "Priya Sharma",   "department": "Engineering",  "role": "Senior Engineer",    "joined": "2021-03-15", "leave_balance": {"annual": 12, "sick": 8}},
    "E002": {"name": "Rahul Mehta",    "department": "Marketing",    "role": "Marketing Manager",  "joined": "2020-07-01", "leave_balance": {"annual": 5,  "sick": 12}},
    "E003": {"name": "Ananya Iyer",    "department": "HR",           "role": "HR Business Partner","joined": "2022-01-10", "leave_balance": {"annual": 18, "sick": 10}},
    "E004": {"name": "Vikram Singh",   "department": "Finance",      "role": "Finance Analyst",    "joined": "2019-11-20", "leave_balance": {"annual": 3,  "sick": 6}},
}

POLICY_SUMMARIES = {
    "leave":       "Employees get 18 days annual leave, 12 days sick leave. Carry-forward allowed up to 6 months.",
    "password":    "Minimum 12 characters, change every 90 days, MFA mandatory for all corporate accounts.",
    "wfh":         "Up to 2 days/week WFH with manager approval. Core hours 10 AM–4 PM IST.",
    "performance": "Bi-annual reviews in June & December. Scale 1–5. Below 2 for 2 cycles triggers a PIP.",
    "devices":     "Full-disk encryption required. Return within 3 days on exit. Remote wipe on failure.",
    "data":        "4 levels: Public, Internal, Confidential, Restricted. Restricted needs CTO approval.",
    "support":     "P1: 1-hr SLA, P2: 4-hr SLA, P3: 24-hr SLA. Raise at help.acmecorp.com.",
}


# ═══════════════════════════════════════════════════════════════════
# TOOL 1: RAG Document Search
# ═══════════════════════════════════════════════════════════════════

@tool
def rag_search(query: str) -> str:
    """
    Search Acme Corp's internal documents (HR policy, IT policy, product FAQ)
    to answer questions about company rules, policies, procedures, and products.
    Use this for any question about leave, passwords, data classification,
    support tickets, AcmeSuite features, browser support, or SLAs.
    Input: a natural language question string.
    """
    try:
        chain = _get_qa_chain()
        result = chain.invoke({"query": query})
        return result["result"].strip()
    except Exception as e:
        return f"RAG search error: {str(e)}"


# ═══════════════════════════════════════════════════════════════════
# TOOL 2: Calculator
# ═══════════════════════════════════════════════════════════════════

# Safe operators — no eval() on arbitrary strings (security risk)
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}

def _safe_eval(node):
    if isinstance(node, ast.Constant):
        return node.n
    elif isinstance(node, ast.BinOp):
        op = _SAFE_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported operator: {node.op}")
        return op(_safe_eval(node.left), _safe_eval(node.right))
    elif isinstance(node, ast.UnaryOp):
        op = _SAFE_OPS.get(type(node.op))
        return op(_safe_eval(node.operand))
    else:
        raise ValueError(f"Unsupported expression: {node}")

@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the numeric result.
    Use this for any arithmetic calculation: addition, subtraction,
    multiplication, division, percentages, powers.
    Input must be a valid math expression string like '18 - 5' or '(12 * 3) / 4'.
    Do NOT use for non-numeric questions.
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval(tree.body)
        return f"{expression} = {round(result, 4)}"
    except Exception as e:
        return f"Calculator error: {str(e)}. Make sure input is a plain math expression."


# ═══════════════════════════════════════════════════════════════════
# TOOL 3: Employee Info Lookup (Mock HR API)
# ═══════════════════════════════════════════════════════════════════

@tool
def get_employee_info(employee_id: str) -> str:
    """
    Look up an employee's details by their employee ID (e.g. E001, E002).
    Returns name, department, role, and joining date.
    Use this when asked about a specific employee's profile or basic information.
    Input: employee ID string like 'E001'.
    """
    emp_id = employee_id.strip().upper()
    emp = MOCK_EMPLOYEES.get(emp_id)
    if not emp:
        return f"Employee '{emp_id}' not found. Valid IDs: {', '.join(MOCK_EMPLOYEES.keys())}"
    return (
        f"Employee ID: {emp_id}\n"
        f"Name: {emp['name']}\n"
        f"Department: {emp['department']}\n"
        f"Role: {emp['role']}\n"
        f"Joined: {emp['joined']}"
    )


# ═══════════════════════════════════════════════════════════════════
# TOOL 4: Leave Balance Checker (Mock API)
# ═══════════════════════════════════════════════════════════════════

@tool
def check_leave_balance(employee_id: str) -> str:
    """
    Check the remaining leave balance for an employee by their employee ID.
    Returns annual leave days remaining and sick leave days remaining.
    Use this when asked about how many leave days an employee has left,
    or whether they can take time off.
    Input: employee ID string like 'E002'.
    """
    emp_id = employee_id.strip().upper()
    emp = MOCK_EMPLOYEES.get(emp_id)
    if not emp:
        return f"Employee '{emp_id}' not found."
    balance = emp["leave_balance"]
    return (
        f"Leave balance for {emp['name']} ({emp_id}):\n"
        f"  Annual leave remaining : {balance['annual']} days\n"
        f"  Sick leave remaining   : {balance['sick']} days"
    )


# ═══════════════════════════════════════════════════════════════════
# TOOL 5: Company Policy Quick Lookup
# ═══════════════════════════════════════════════════════════════════

@tool
def get_company_policy(topic: str) -> str:
    """
    Get a quick one-line summary of a specific Acme Corp policy topic.
    Use this for quick policy lookups when a short answer is enough.
    Available topics: leave, password, wfh, performance, devices, data, support.
    Input: one of the topic strings listed above (e.g. 'leave' or 'password').
    For detailed answers, prefer rag_search instead.
    """
    topic_clean = topic.strip().lower()
    summary = POLICY_SUMMARIES.get(topic_clean)
    if summary:
        return f"Policy summary [{topic_clean}]: {summary}"
    available = ", ".join(POLICY_SUMMARIES.keys())
    return f"Topic '{topic_clean}' not found. Available topics: {available}"


# ── Export all tools as a list ────────────────────────────────────
ALL_TOOLS = [
    rag_search,
    calculator,
    get_employee_info,
    check_leave_balance,
    get_company_policy,
]
