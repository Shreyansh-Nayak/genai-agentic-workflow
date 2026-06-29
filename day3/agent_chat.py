"""
Day 3 BONUS — Interactive Agent CLI
=====================================
Chat with the Acme Corp AI Agent.
It decides which tool(s) to use based on your question.
Type 'tools' to see available tools.
Type 'quit' to exit.
"""

import os
import sys
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.agents import AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from tools import ALL_TOOLS

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY or GROQ_API_KEY == "gsk_your_key_here":
    print("❌ GROQ_API_KEY not set.")
    sys.exit(1)

llm = ChatGroq(api_key=GROQ_API_KEY, model_name="llama-3.1-8b-instant", temperature=0, max_tokens=1024)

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

Begin!

Question: {input}
Thought:{agent_scratchpad}""")

agent = create_react_agent(llm=llm, tools=ALL_TOOLS, prompt=REACT_PROMPT)
agent_executor = AgentExecutor(
    agent=agent, tools=ALL_TOOLS,
    verbose=False,               # set True to see reasoning steps
    max_iterations=6,
    handle_parsing_errors=True,
)

print("\n" + "=" * 58)
print("  🤖  Acme Corp AI Agent  |  Powered by Groq + Llama 3.1")
print("=" * 58)
print("  Ask anything about policies, employees, or do math!")
print("  Try: 'How many leave days does E001 have?'")
print("       'What is 18 * 12?'")
print("       'Look up E003 and tell me the WFH policy'")
print("  Commands: 'tools' | 'verbose' (toggle) | 'quit'")
print("=" * 58 + "\n")

verbose_mode = False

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

    if user_input.lower() == "tools":
        print("\n🔧 Available tools:")
        for t in ALL_TOOLS:
            print(f"  • {t.name}: {t.description[:80]}...")
        print()
        continue

    if user_input.lower() == "verbose":
        verbose_mode = not verbose_mode
        agent_executor.verbose = verbose_mode
        print(f"🔍 Verbose mode: {'ON (shows reasoning)' if verbose_mode else 'OFF'}\n")
        continue

    result = agent_executor.invoke({"input": user_input})
    answer = result["output"]

    steps = result.get("intermediate_steps", [])
    tools_used = [step[0].tool for step in steps]

    print(f"\n🤖 Agent: {answer}")
    if tools_used:
        print(f"   🔧 Tools used: {' → '.join(tools_used)}\n")
    else:
        print()
