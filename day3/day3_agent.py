"""
Day 3 — Agentic Workflow: LangChain Agent with Tool-Calling
===========================================================
What is an Agent?
  An agent is an LLM that can:
    1. READ a question
    2. THINK about what it needs (Thought)
    3. PICK a tool to call (Action)
    4. READ the tool's output (Observation)
    5. REPEAT steps 2–4 until it has enough info
    6. Give a final answer

This is the ReAct pattern:  Reason → Act → Observe → Repeat

Today's agent has 5 tools:
  rag_search          → searches company documents (FAISS + Groq RAG)
  calculator          → evaluates math expressions
  get_employee_info   → mock HR API (employee profiles)
  check_leave_balance → mock leave balance checker
  get_company_policy  → quick policy summaries

The agent dynamically decides which tool(s) to use — we never hardcode it.
"""

import os
import sys
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain.agents import AgentExecutor, create_react_agent
from langchain import hub
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory

from tools import ALL_TOOLS

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY or GROQ_API_KEY == "gsk_your_key_here":
    print("❌ GROQ_API_KEY not set. Add it to your .env file.")
    sys.exit(1)


# ─────────────────────────────────────────────
# STEP 1: LLM SETUP
# ─────────────────────────────────────────────

print("=" * 60)
print("STEP 1: Setting up Groq LLM...")
print("=" * 60)

llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model_name="llama-3.1-8b-instant",
    temperature=0,        # 0 = fully deterministic for agent reasoning
    max_tokens=1024,      # agents need more tokens for Thought/Action/Observation
)

print("✅ LLM ready")


# ─────────────────────────────────────────────
# STEP 2: DEFINE THE AGENT PROMPT
# ─────────────────────────────────────────────
# The ReAct prompt teaches the LLM the Thought→Action→Observation loop.
# We define it manually here (instead of pulling from LangChain Hub)
# so you can see exactly what the agent is given.
#
# {tools}          → auto-filled: list of tool names + docstrings
# {tool_names}     → auto-filled: comma-separated tool names
# {input}          → the user's question
# {agent_scratchpad} → auto-filled: running Thought/Action/Obs history

print("\n" + "=" * 60)
print("STEP 2: Building ReAct agent prompt...")
print("=" * 60)

REACT_PROMPT = PromptTemplate.from_template("""You are a helpful AI assistant for Acme Corp employees.
You have access to the following tools:

{tools}

Use the following format STRICTLY:

Question: the input question you must answer
Thought: think about what you need to do and which tool to use
Action: the action to take, must be one of [{tool_names}]
Action Input: the input to the action tool
Observation: the result of the action
... (repeat Thought/Action/Action Input/Observation as needed)
Thought: I now know the final answer
Final Answer: the final answer to the original question

Important rules:
- Only use tools from the list above
- Never make up information — always use a tool to look it up
- For math questions, always use the calculator tool
- For employee lookups, always use get_employee_info or check_leave_balance
- For policy questions, try get_company_policy first, use rag_search for details

Begin!

Question: {input}
Thought:{agent_scratchpad}""")

print("✅ ReAct prompt ready")


# ─────────────────────────────────────────────
# STEP 3: CREATE THE AGENT
# ─────────────────────────────────────────────
# create_react_agent binds: LLM + Tools + Prompt → a runnable agent
# AgentExecutor wraps the agent and handles the loop:
#   - Runs the agent
#   - Parses Action / Action Input
#   - Calls the right tool
#   - Feeds Observation back to the agent
#   - Repeats until "Final Answer:" is seen

print("\n" + "=" * 60)
print("STEP 3: Creating ReAct agent...")
print("=" * 60)

agent = create_react_agent(
    llm=llm,
    tools=ALL_TOOLS,
    prompt=REACT_PROMPT,
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=ALL_TOOLS,
    verbose=True,          # ← prints every Thought/Action/Observation
    max_iterations=6,      # stop after 6 steps to prevent infinite loops
    handle_parsing_errors=True,  # gracefully handle LLM formatting mistakes
    return_intermediate_steps=True,  # capture all steps for analysis
)

print(f"✅ Agent ready with {len(ALL_TOOLS)} tools:")
for t in ALL_TOOLS:
    print(f"   • {t.name}")


# ─────────────────────────────────────────────
# STEP 4: TEST — SINGLE TOOL QUERIES
# ─────────────────────────────────────────────
# These are straightforward queries — each uses exactly one tool.
# Watch the verbose output to see the agent's reasoning.

print("\n" + "=" * 60)
print("STEP 4: Testing single-tool queries...")
print("=" * 60)

single_tool_tests = [
    ("POLICY",   "What is the work from home policy?"),
    ("EMPLOYEE", "Give me the profile of employee E002"),
    ("LEAVE",    "How many leave days does E001 have left?"),
    ("MATH",     "What is 18 minus 5 plus 3?"),
]

for label, query in single_tool_tests:
    print(f"\n{'─'*55}")
    print(f"[{label}] Query: {query}")
    print('─'*55)
    result = agent_executor.invoke({"input": query})
    print(f"\n✅ Final Answer: {result['output']}")


# ─────────────────────────────────────────────
# STEP 5: TEST — MULTI-TOOL QUERIES
# ─────────────────────────────────────────────
# These require the agent to chain multiple tools together.
# This is what makes agents powerful — no hardcoding required.

print("\n" + "=" * 60)
print("STEP 5: Testing multi-tool queries (tool chaining)...")
print("=" * 60)

multi_tool_tests = [
    (
        "LEAVE + MATH",
        "Employee E004 wants to take 5 days off. How many annual leave days will they have left after?"
        # Agent should: check_leave_balance(E004) → calculator(3 - 5)
    ),
    (
        "EMPLOYEE + POLICY",
        "Look up employee E003 and tell me what the performance review process is."
        # Agent should: get_employee_info(E003) + rag_search(performance review)
    ),
    (
        "LEAVE + POLICY",
        "Employee E002 is sick. How many sick days do they have left, and do they need a medical certificate?"
        # Agent should: check_leave_balance(E002) + rag_search(sick leave certificate)
    ),
]

for label, query in multi_tool_tests:
    print(f"\n{'─'*55}")
    print(f"[{label}]")
    print(f"Query: {query}")
    print('─'*55)
    result = agent_executor.invoke({"input": query})
    print(f"\n✅ Final Answer: {result['output']}")

    # Show which tools were used
    steps = result.get("intermediate_steps", [])
    tools_used = [step[0].tool for step in steps]
    print(f"🔧 Tools used: {' → '.join(tools_used)}")


# ─────────────────────────────────────────────
# STEP 6: INSPECT THE CHAIN-OF-THOUGHT
# ─────────────────────────────────────────────
# This shows you exactly how the agent reasons step by step.
# Understanding this is key to debugging and improving agents.

print("\n" + "=" * 60)
print("STEP 6: Chain-of-thought inspection...")
print("=" * 60)

inspect_query = "What is the maximum number of WFH days per week, and how many days per month is that?"

print(f"Query: {inspect_query}\n")
result = agent_executor.invoke({"input": inspect_query})

print("\n--- Step-by-step breakdown ---")
for i, (action, observation) in enumerate(result["intermediate_steps"], 1):
    print(f"\n[Step {i}]")
    print(f"  Tool      : {action.tool}")
    print(f"  Input     : {action.tool_input}")
    print(f"  Log       : {action.log.strip()[:200]}")
    print(f"  Observation: {str(observation)[:200]}")

print(f"\n🏁 Final Answer: {result['output']}")


# ─────────────────────────────────────────────
# STEP 7: EDGE CASE — AGENT HANDLING UNKNOWNS
# ─────────────────────────────────────────────
# A well-designed agent should gracefully say "I don't know"
# instead of hallucinating when info isn't in the tools.

print("\n" + "=" * 60)
print("STEP 7: Edge case — question outside tool scope...")
print("=" * 60)

edge_query = "What is the stock price of Acme Corp today?"
print(f"Query: {edge_query}\n")
result = agent_executor.invoke({"input": edge_query})
print(f"✅ Agent response: {result['output']}")


print("\n" + "=" * 60)
print("🎉 Day 3 Complete!")
print("   ✅ ReAct agent with 5 tools")
print("   ✅ Single-tool routing (policy, employee, math)")
print("   ✅ Multi-tool chaining")
print("   ✅ Chain-of-thought inspection")
print("   ✅ Graceful unknown handling")
print("\n   Next → Day 4: SLM fine-tuning with LoRA/PEFT")
print("=" * 60)
