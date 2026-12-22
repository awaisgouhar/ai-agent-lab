import requests
from bs4 import BeautifulSoup
from datetime import date
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain.agents import create_agent

# 1. Local Brain
llm = ChatOllama(model="qwen2.5:1.5b", temperature=0)

# 2. SEO Inspection Tools
@tool
def audit_webpage(url: str) -> str:
    """Fetches a webpage and extracts key on-page SEO metrics (title, meta description, H1s, H2s, word count, and images missing alt text)."""
    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; SEOAgentLab/1.0)"}
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        title = soup.title.string.strip() if soup.title and soup.title.string else "MISSING"
        meta_desc_tag = soup.find("meta", attrs={"name": "description"})
        meta_desc = meta_desc_tag["content"].strip() if meta_desc_tag and meta_desc_tag.get("content") else "MISSING"
        
        h1s = [h.get_text(strip=True) for h in soup.find_all("h1")]
        h2s = [h.get_text(strip=True) for h in soup.find_all("h2")][:10]
        
        images = soup.find_all("img")
        missing_alt = sum(1 for img in images if not img.get("alt") or not img.get("alt").strip())
        
        words = len(soup.get_text(" ", strip=True).split())

        return (
            f"URL: {url}\n"
            f"Title ({len(title)} chars): {title}\n"
            f"Meta Description ({len(meta_desc)} chars): {meta_desc}\n"
            f"H1 Tags ({len(h1s)}): {h1s}\n"
            f"Top H2 Tags: {h2s}\n"
            f"Word Count: {words}\n"
            f"Images Missing Alt Text: {missing_alt} out of {len(images)}"
        )
    except Exception as e:
        return f"Failed to audit {url}: {e}"

@tool
def save_daily_seo_plan(content: str) -> str:
    """Saves the daily SEO audit and action plan to a dated markdown file."""
    filename = f"seo_report_{date.today().isoformat()}.md"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Saved daily SEO report to {filename}"

tools = [audit_webpage, save_daily_seo_plan]

# 3. Build the SEO Agent
system_prompt = (
    "You are a technical and on-page SEO specialist. When given a URL:\n"
    "1. Always call 'audit_webpage' first to inspect the live HTML.\n"
    "2. Identify specific issues (e.g., title length not 50-60 chars, missing/short meta description, missing/multiple H1s, thin content, missing image alt text).\n"
    "3. Write concrete, copy-pasteable rewrites for the Title Tag, Meta Description, and H1.\n"
    "4. Save the complete report using 'save_daily_seo_plan'."
)

agent = create_agent(llm, tools, system_prompt=system_prompt)

# 4. Run a Daily Audit
target_url = input("Enter the website URL to audit (e.g., https://example.com): ").strip()
if not target_url.startswith("http"):
    target_url = "https://" + target_url

print(f"\nRunning daily SEO audit for {target_url}...\n")
for step in agent.stream({"messages": [("user", f"Perform a full on-page SEO audit on {target_url} and save the action plan.")]}, stream_mode="values"):
    last_msg = step["messages"][-1]
    if last_msg.type == "ai" and last_msg.tool_calls:
        print(f"  -> [Tool Call] {last_msg.tool_calls[0]['name']}({last_msg.tool_calls[0]['args']})")
    elif last_msg.type == "ai" and last_msg.content:
        print(f"\nFinal SEO Report:\n{last_msg.content}")
