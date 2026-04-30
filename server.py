import os
import json
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI
import chromadb
from mcp.server.fastmcp import FastMCP

# ── Load environment variables from .env ────────────
load_dotenv()

# ── NVIDIA Build client ──────────────────────────────
nvidia_client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("NVIDIA_API_KEY")
)

# ── ChromaDB — local vector store ───────────────────
chroma_client = chromadb.PersistentClient(path="./chroma_db")
faq_collection = chroma_client.get_or_create_collection(
    name="faqs",
    metadata={"hnsw:space": "cosine"}
)

# ── MCP Server ───────────────────────────────────────
mcp = FastMCP("support-copilot")

# ── Mock customer database ───────────────────────────
CUSTOMERS = {
    "C001": {
        "name": "Sarah Mueller",
        "email": "sarah.m@email.com",
        "plan": "Car Insurance Premium",
        "premium_monthly": 89.50,
        "status": "active",
        "member_since": "2021-03-15",
        "open_claims": 1,
        "last_claim_date": "2024-11-02",
        "notes": "Long-term customer, always pays on time"
    },
    "C002": {
        "name": "Thomas Becker",
        "email": "t.becker@email.com",
        "plan": "Health Insurance Basic",
        "premium_monthly": 142.00,
        "status": "active",
        "member_since": "2023-07-01",
        "open_claims": 0,
        "last_claim_date": None,
        "notes": "New customer, no claims yet"
    },
    "C003": {
        "name": "Anna Hoffman",
        "email": "anna.h@email.com",
        "plan": "Home Insurance Plus",
        "premium_monthly": 54.00,
        "status": "suspended",
        "member_since": "2019-11-20",
        "open_claims": 2,
        "last_claim_date": "2024-12-10",
        "notes": "Payment overdue — handle with care"
    }
}

# ── Mock FAQ knowledge base ───────────────────────────

FAQS = [
    {
        "id": "F001",
        "category": "billing",
        "question": "Why did my premium increase?",
        "answer": (
            "Premiums are reviewed every year based on three factors: "
            "your claims history, regional risk data, and overall market changes. "
            "If you filed a claim last year, your risk profile may have changed. "
            "Offer the customer a free review call with our advisor team."
        )
    },
    {
        "id": "F002",
        "category": "claims",
        "question": "How long does a claim take to process?",
        "answer": (
            "Standard claims are processed within 5-10 business days. "
            "Complex cases (e.g. accidents with third parties) can take up to 30 days. "
            "Customer can track their claim status in the app under 'My Claims'."
        )
    },
    {
        "id": "F003",
        "category": "cancellation",
        "question": "How can I cancel my policy?",
        "answer": (
            "Customers can cancel with 4 weeks notice before their renewal date. "
            "Cancellation must be submitted in writing via email or the app. "
            "Early cancellation outside renewal window may incur a small fee. "
            "Always try to offer a plan downgrade before cancellation."
        )
    },
    {
        "id": "F004",
        "category": "billing",
        "question": "Customer missed a payment — what happens?",
        "answer": (
            "After a missed payment, we send 2 reminders over 14 days. "
            "If unpaid after 30 days, the policy is suspended (not cancelled). "
            "Customer has 60 days to pay before full cancellation. "
            "Offer a payment plan if they're facing financial difficulty."
        )
    },
    {
        "id": "F005",
        "category": "coverage",
        "question": "What does the Premium plan cover?",
        "answer": (
            "Premium plan covers: full comprehensive damage, theft, third-party liability, "
            "roadside assistance 24/7, and a replacement vehicle for up to 14 days. "
            "It does NOT cover: racing events, driving under influence, intentional damage."
        )
    }
]

# ── Interaction log ───────────────────────────────────
# Every lookup gets saved here
INTERACTION_LOG = []

# ═══════════════════════════════════════════════════
#  FAQ INDEXING — server start ayinappudu run avutundi
#  FAQs → embeddings → ChromaDB lo store
# ═══════════════════════════════════════════════════
def index_faqs():
    """
    Convert FAQs to vector embeddings and store in ChromaDB.
    Skips indexing if FAQs are already indexed.
    """
    existing = faq_collection.count()
    if existing == len(FAQS):
        print(f"✅ FAQs already indexed ({existing} entries)", flush=True)
        return

    print("📚 Indexing FAQs into ChromaDB...", flush=True)

    for faq in FAQS:
        text_to_embed = f"{faq['question']} {faq['answer']}"

        response = nvidia_client.embeddings.create(
            model="nvidia/nv-embedqa-e5-v5",
            input=text_to_embed,
            encoding_format="float",
            extra_body={"input_type": "passage", "truncate": "END"}
        )

        embedding = response.data[0].embedding

        faq_collection.upsert(
            ids=[faq["id"]],
            embeddings=[embedding],
            documents=[faq["answer"]],
            metadatas=[{
                "question": faq["question"],
                "category": faq["category"]
            }]
        )
        print(f"  ✓ Indexed: {faq['question'][:50]}", flush=True)

    print(f"✅ All {len(FAQS)} FAQs indexed!", flush=True)

# ── Tool: get_customer ───────────────────────────────
@mcp.tool()
def get_customer(customer_id: str) -> dict:
    """
    Look up a customer's full profile by their customer ID.
    Use this when the agent mentions a customer ID like C001, C002.
    Returns their plan, status, claims history and agent notes.
    """
    customer_id = customer_id.upper().strip()

    if customer_id not in CUSTOMERS:
        return {
            "error": f"Customer {customer_id} not found.",
            "hint": "Valid IDs are: " + ", ".join(CUSTOMERS.keys())
        }

    customer = CUSTOMERS[customer_id].copy()

    INTERACTION_LOG.append({
        "action": "customer_lookup",
        "customer_id": customer_id,
        "timestamp": datetime.now().isoformat()
    })

    customer["customer_id"] = customer_id
    return customer

#═══════════════════════════════════════════════════
#  TOOL 2: search_faq — semantic search version
#  Agent query → vector → closest FAQ match
# ═══════════════════════════════════════════════════
@mcp.tool()
def search_faq(query: str) -> dict:
    """
    Search the FAQ knowledge base using semantic search.
    Use this when the customer has ANY question about their
    policy, billing, claims, cancellation or coverage.
    Works even if the exact words don't match — understands meaning.
    """
    response = nvidia_client.embeddings.create(
        model="nvidia/nv-embedqa-e5-v5",
        input=query,
        encoding_format="float",
        extra_body={"input_type": "query", "truncate": "END"}
    )
    query_embedding = response.data[0].embedding

    results = faq_collection.query(
        query_embeddings=[query_embedding],
        n_results=2,                    # top 2 only
        include=["documents", "metadatas", "distances"]
    )

    if not results["ids"][0]:
        return {
            "found": False,
            "message": "No relevant FAQ found. Escalate to senior agent.",
            "query": query
        }

    matches = []
    for i, faq_id in enumerate(results["ids"][0]):
        distance = results["distances"][0][i]

        similarity = round(1 - (distance / 2), 2)

        matches.append({
            "id": faq_id,
            "similarity_score": similarity,
            "category": results["metadatas"][0][i]["category"],
            "question": results["metadatas"][0][i]["question"],
            "answer": results["documents"][0][i]
        })

    INTERACTION_LOG.append({
        "action": "faq_search",
        "query": query,
        "results_found": len(matches),
        "top_match": matches[0]["question"] if matches else None,
        "timestamp": datetime.now().isoformat()
    })

    return {
        "found": True,
        "query": query,
        "total_matches": len(matches),
        "results": matches
    }

# ═══════════════════════════════════════════════════
#  TOOL 3: log_interaction
#  Agent conversation — full interaction save
# ═══════════════════════════════════════════════════
@mcp.tool()
def log_interaction(
    customer_id: str,
    issue_summary: str,
    resolution: str,
    status: str = "resolved"
) -> dict:
    """
    Log a completed support interaction for audit trail.
    Use this at the END of every customer conversation.
    Status options: resolved, escalated, pending, callback_needed.
    """
    customer_id = customer_id.upper().strip()

    customer_name = "Unknown"
    if customer_id in CUSTOMERS:
        customer_name = CUSTOMERS[customer_id]["name"]

    interaction = {
        "id": f"LOG-{len(INTERACTION_LOG) + 1:04d}",
        "customer_id": customer_id,
        "customer_name": customer_name,
        "issue_summary": issue_summary,
        "resolution": resolution,
        "status": status,
        "timestamp": datetime.now().isoformat(),
        "lookups_done": len(INTERACTION_LOG)
    }

    INTERACTION_LOG.append({
        "action": "interaction_logged",
        **interaction
    })

    return {
        "logged": True,
        "interaction_id": interaction["id"],
        "customer": customer_name,
        "status": status,
        "message": f"Interaction {interaction['id']} saved successfully."
    }


# ═══════════════════════════════════════════════════
#  RESOURCE 1: DIRECT — support://customers
#  All customers list — always available in context
#  App injects this before chat starts
# ═══════════════════════════════════════════════════
@mcp.resource("support://customers")
def get_all_customers() -> str:
    """
    List of all customers with basic info.
    Injected automatically when agent opens a chat.
    Claude uses this to answer basic customer questions
    without calling get_customer tool every time.
    """
    customers_summary = []
    for cid, data in CUSTOMERS.items():
        customers_summary.append({
            "customer_id": cid,
            "name": data["name"],
            "plan": data["plan"],
            "status": data["status"],
            "open_claims": data["open_claims"]
        })
    return json.dumps({
        "total_customers": len(customers_summary),
        "customers": customers_summary
    }, indent=2)

# ═══════════════════════════════════════════════════
#  RESOURCE 2: TEMPLATED — support://customer/{customer_id}
#  One specific customer — full details
#  URI example: support://customer/C001
# ═══════════════════════════════════════════════════
@mcp.resource("support://customer/{customer_id}")
def get_customer_resource(customer_id: str) -> str:
    """
    Full profile of one specific customer as plain text.
    URI example: support://customer/C001
    Use when app needs to inject one customer's
    full context before the conversation starts.
    """
    customer_id = customer_id.upper().strip()

    if customer_id not in CUSTOMERS:
        return f"Customer {customer_id} not found."

    c = CUSTOMERS[customer_id]

    # Plain text return — not JSON
    # Claude context easier to read
    return f"""CUSTOMER PROFILE
================
ID:           {customer_id}
Name:         {c['name']}
Email:        {c['email']}
Plan:         {c['plan']}
Status:       {c['status'].upper()}
Monthly:      €{c['premium_monthly']}
Member Since: {c['member_since']}
Open Claims:  {c['open_claims']}
Last Claim:   {c['last_claim_date'] or 'None'}

AGENT NOTES:
{c['notes']}"""

# ═══════════════════════════════════════════════════
#  PROMPT 1: draft_response
#  Returns one UserMessage — simple single-turn prompt
# ═══════════════════════════════════════════════════
@mcp.prompt()
def draft_response(
    customer_id: str,
    issue: str,
    resolution: str
) -> str:
    """
    Draft a professional customer response.
    Use when agent needs to write a reply to the customer.
    Produces consistent, professional tone every time.
    """
    customer_id = customer_id.upper().strip()
    customer_name = "Customer"
    customer_plan = "Insurance Plan"
    if customer_id in CUSTOMERS:
        customer_name = CUSTOMERS[customer_id]["name"]
        customer_plan = CUSTOMERS[customer_id]["plan"]

    return f"""You are a professional customer support writer 
for an insurance company.

Draft a warm, professional email response for:

Customer: {customer_name}
Plan: {customer_plan}
Issue: {issue}
Resolution: {resolution}

Rules:
- Start with "Dear {customer_name},"
- Acknowledge their concern first
- Explain the resolution clearly
- Offer further help
- End with "Best regards, Support Team"
- Max 150 words
- Professional but warm tone

Write the email now:"""

# ═══════════════════════════════════════════════════
#  PROMPT 2: escalation_workflow — multi-turn prompt
#  Complex issues → senior agent ki escalate
#  Returns list of messages — conversation scaffold
# ═══════════════════════════════════════════════════
@mcp.prompt()
def escalation_workflow(
    customer_id: str,
    issue: str,
    attempts: str = "none"
) -> list:
    """
    Multi-turn escalation workflow for complex issues.
    Use when issue cannot be resolved at first level.
    Guides agent through proper escalation process.
    """
    from mcp.server.fastmcp.prompts.base import UserMessage, AssistantMessage

    customer_id = customer_id.upper().strip()
    customer_name = "Customer"
    customer_status = "active"
    open_claims = 0

    if customer_id in CUSTOMERS:
        customer_name = CUSTOMERS[customer_id]["name"]
        customer_status = CUSTOMERS[customer_id]["status"]
        open_claims = CUSTOMERS[customer_id]["open_claims"]

    return [
        # Turn 1 — Agent presents the problem
        UserMessage(
            f"I need to escalate this case.\n\n"
            f"Customer: {customer_name} ({customer_id})\n"
            f"Status: {customer_status}\n"
            f"Open Claims: {open_claims}\n"
            f"Issue: {issue}\n"
            f"Already attempted: {attempts}\n\n"
            f"Help me handle this escalation properly."
        ),
        # Turn 2 — Claude commits to structured approach
        # This is pre-injected — Claude continues from here
        AssistantMessage(
            f"I'll help you escalate {customer_name}'s case. "
            f"I'll cover: (1) urgency assessment, "
            f"(2) recommended escalation level, "
            f"(3) what to tell the customer now, "
            f"(4) escalation email draft."
        ),
        # Turn 3 — Agent triggers the full workflow
        UserMessage(
            "Please go through all 4 steps now."
        ),
    ]

if __name__ == "__main__":
    print("🚀 Support Copilot MCP server starting...", flush=True)
    index_faqs()
    mcp.run()