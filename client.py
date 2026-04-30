import asyncio
import json
import os
from dotenv import load_dotenv
from openai import OpenAI
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# ── Load .env ─────────────────────────────────────
load_dotenv()

# ── NVIDIA client for chat ────────────────────────
llm_client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("NVIDIA_API_KEY")
)

MODEL = "meta/llama-3.3-70b-instruct"

# ── Server script location ────────────────────────
SERVER_SCRIPT = os.path.join(
    os.path.dirname(__file__),
    "server.py"
)

async def run():
    print("\n" + "═" * 50)
    print("  Support Copilot — AI Agent")
    print("═" * 50)

    # ── Connect to MCP server ──────────────────────
    print("\n📡 Connecting to support-copilot server...")
    server_params = StdioServerParameters(
        command="python",
        args=[SERVER_SCRIPT]
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:

            # ── Initialize ─────────────────────────
            init = await session.initialize()
            print(f"✅ Connected: {init.serverInfo.name}")

            # ── Discover tools ─────────────────────
            # MCP tools → NVIDIA/OpenAI format convert
            print("\n🔧 Loading tools...")
            tools_result = await session.list_tools()

            # Convert MCP schema → OpenAI/NVIDIA format
            llm_tools = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.inputSchema,
                    }
                }
                for t in tools_result.tools
            ]
            print(f"   Tools: {[t['function']['name'] for t in llm_tools]}")

            # ── Load customer index as context ──────
            print("📄 Loading customer context...")
            try:
                res = await session.read_resource("support://customers")
                customers_context = res.contents[0].text
                data = json.loads(customers_context)
                print(f"   {data['total_customers']} customers loaded")
            except Exception:
                customers_context = "No customers found."
                print("   No customers found")

            # ── System prompt ───────────────────────
            system_prompt = f"""You are an AI support copilot for an insurance company.
You help support agents answer customer questions quickly and accurately.

You have access to tools:
- get_customer: lookup customer profile by ID
- search_faq: search knowledge base semantically
- log_interaction: save interaction at conversation end

CURRENT CUSTOMERS IN SYSTEM:
{customers_context}

Instructions:
- When agent mentions customer ID → call get_customer
- When customer has a question → call search_faq
- At conversation end → always call log_interaction
- Always show: customer details, FAQ answer found, 
  and suggested word-for-word response for agent to use
- If customer not found → do NOT search FAQ Just ask agent to verify customer ID
- Always suggest next steps to agent"""

            print("\n" + "─" * 50)
            print("💬 Chat started! Type your message.")
            print("   Try: 'C001 customer asking why premium went up'")
            print("   Type 'quit' to exit")
            print("─" * 50)

            # ── Conversation history ────────────────
            conversation = []

            # ── Chat loop ───────────────────────────
            while True:
                # Agent input
                try:
                    user_input = input("\nAgent: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\n👋 Goodbye!")
                    break

                if user_input.lower() in ("quit", "exit", "q"):
                    print("👋 Goodbye!")
                    break
                if not user_input:
                    continue

                # Add to history
                conversation.append({
                    "role": "user",
                    "content": user_input
                })

                # ── Tool call loop ───────────────────
                while True:
                    response = llm_client.chat.completions.create(
                        model=MODEL,
                        messages=[
                            {"role": "system", "content": system_prompt}
                        ] + conversation,
                        tools=llm_tools,
                        temperature=0.2,
                        max_tokens=1024,
                    )

                    msg = response.choices[0].message
                    finish_reason = response.choices[0].finish_reason

                    # ── CASE 1: No tool call — final answer
                    if finish_reason == "stop":
                        print(f"\nCopilot: {msg.content}")
                        conversation.append({
                            "role": "assistant",
                            "content": msg.content
                        })
                        break

                    # ── CASE 2: Tool call requested
                    elif finish_reason == "tool_calls":
                        # Add assistant message with tool calls
                        conversation.append({
                            "role": "assistant",
                            "content": msg.content or "",
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments
                                    }
                                }
                                for tc in msg.tool_calls
                            ]
                        })

                        # Process each tool call
                        for tc in msg.tool_calls:
                            tool_name = tc.function.name
                            tool_args = json.loads(tc.function.arguments)
                            print(f"\n  ⚡ {tool_name}({tool_args})")

                            # ── Route to MCP server ──
                            try:
                                result = await session.call_tool(
                                    tool_name, tool_args
                                )
                                result_text = result.content[0].text
                                print(f"  ✅ Done")
                            except Exception as e:
                                result_text = f"Error: {str(e)}"
                                print(f"  ❌ {result_text}")

                            # Feed result back
                            conversation.append({
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": result_text
                            })
                        # Loop again — LLM processes results


# ── Entry point ───────────────────────────────────
if __name__ == "__main__":
    asyncio.run(run())


