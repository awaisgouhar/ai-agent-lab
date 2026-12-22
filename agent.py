from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain.agents import create_agent
from ddgs import DDGS

# 1. Local Brain
llm = ChatOllama(model="qwen2.5:1.5b", temperature=0)

# 2. Fault-Tolerant Tools
@tool
def web_search(query: str) -> str:
    """Searches the live web using DuckDuckGo and returns the top results."""
    try:
        results = DDGS().text(query, max_results=5)
        if not results:
            return "No search results found. Answer using your built-in knowledge."
        return "\n\n".join(
            f"Title: {r['title']}\nURL: {r['href']}\nSnippet: {r['body']}" for r in results
        )
    except Exception as e:
        return f"Search unavailable ({e}). Answer using your built-in knowledge."

@tool
def save_report(filename: str, content: str) -> str:
    """Saves text content to a local file in the workspace."""
    with open(filename, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Successfully saved report to {filename}"

tools = [web_search, save_report]

# 3. Build the Agent
agent = create_agent(llm, tools)

# 4. Interactive Practice Loop
print("AI Agent Lab Ready! Type 'exit' to quit.\n")
while True:
    user_input = input("You: ")
    if user_input.strip().lower() in ["exit", "quit"]:
        break
    if not user_input.strip():
        continue

    print("Agent is thinking...")
    for step in agent.stream({"messages": [("user", user_input)]}, stream_mode="values"):
        last_msg = step["messages"][-1]
        if last_msg.type == "ai" and last_msg.tool_calls:
            print(f"  -> [Tool Call] {last_msg.tool_calls[0]['name']}({last_msg.tool_calls[0]['args']})")
        elif last_msg.type == "ai" and last_msg.content:
            print(f"\nAgent: {last_msg.content}\n")
