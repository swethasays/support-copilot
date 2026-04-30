# Support Copilot — MCP Server

A customer support assistant built with Model Context Protocol (MCP).
Designed for insurance and finance companies where support agents handle
high volumes of customer calls daily.

---

## The Problem

Support agents spend most of their time on repetitive lookups:
- Find customer profile
- Search internal FAQ wiki
- Write a response
- Log the interaction

This takes 5–8 minutes per call. Multiplied across hundreds of calls a day,
it's a significant cost and quality problem.

---

## What This Does

Agent types a single sentence describing the customer's issue.
The AI handles the rest:

```
Agent: C001 customer asking why premium went up

  ⚡ get_customer → Sarah Mueller, Premium plan, 1 open claim
  ⚡ search_faq   → FAQ F001: annual review process explained
  ⚡ log_interaction → saved as LOG-0001, status: resolved

Copilot: Customer is Sarah Mueller on Car Insurance Premium.
         Her premium increased due to her open claim from 2024.
         Tell her: "Sarah, premiums are reviewed annually based
         on claims history and market data. Since you filed a
         claim last year, your risk profile changed. I can
         arrange a free advisor call to review your plan."
```

---

## Tech Stack

- **MCP (Model Context Protocol)** — Anthropic's open standard for connecting AI to tools
- **NVIDIA Build API** — embeddings (`nv-embedqa-e5-v5`) + chat (`LLaMA 3.3 70B`)
- **ChromaDB** — local vector store for semantic FAQ search
- **Python MCP SDK** — FastMCP for server, ClientSession for client

---

## MCP Concepts Used

| Primitive | Implementation |
|-----------|---------------|
| **Tools** | `get_customer`, `search_faq`, `log_interaction` |
| **Direct Resource** | `support://customers` — all customers injected as context |
| **Templated Resource** | `support://customer/{id}` — one customer's full profile |
| **Simple Prompt** | `draft_response` — professional email draft |
| **Multi-turn Prompt** | `escalation_workflow` — guided escalation scaffold |

---

## Project Structure

```
support_copilot/
├── server.py        # MCP server — tools, resources, prompts
├── client.py        # MCP client — connects server to LLaMA
├── .env             # API keys (not committed)
├── .env.example     # Template for environment variables
├── requirements.txt # Python dependencies
└── chroma_db/       # Vector store (auto-generated, not committed)
```

---

## Setup

**1. Clone and create virtual environment**
```bash
git clone https://github.com/yourusername/support-copilot.git
cd support-copilot
python -m venv venv
source venv/bin/activate
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Add your API key**
```bash
cp .env.example .env
# Add your NVIDIA Build API key to .env
```

**4. Run**
```bash
python client.py
```

---

## Testing with MCP Inspector

```bash
npx @modelcontextprotocol/inspector python server.py
```

Open `http://localhost:5173` to test tools, resources, and prompts
directly without the LLM — useful for development and debugging.

---

## Current Limitations

This is a learning project built to understand MCP concepts end-to-end.
It is not production-ready as-is.

- **Mock data only** — 3 customers, 5 FAQs hardcoded in Python dicts
- **No UI** — terminal-based interface only
- **Single user** — stdio transport, runs locally
- **No authentication** — anyone can access the server
- **No persistence** — interaction logs lost on server restart
- **Small FAQ set** — semantic search works but untested at scale

## What Makes It Real-World Ready

The MCP structure is production-grade. To deploy at a company like Check24:

1. Replace `CUSTOMERS` dict → real database query
2. Replace `FAQS` list → hosted vector DB with thousands of FAQs
3. Switch `mcp.run()` → `mcp.run(transport="streamable-http")`
4. Add authentication layer
5. Deploy server to cloud

**The MCP server code stays identical. Only the data layer changes.**

---

## Why MCP

MCP decouples the AI layer from the business logic layer.
The same server can be used by Claude Desktop, a custom web app,
or any other MCP-compatible client — without changing the server code.