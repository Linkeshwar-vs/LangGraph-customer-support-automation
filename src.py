"""
===========================================================
AI-Powered Customer Support Automation using LangGraph
===========================================================

Author:
    University Project

Description:
    Complete Customer Support Automation System using

    - LangGraph
    - LangChain
    - SQLite Memory
    - RAG
    - FAISS
    - HuggingFace Embeddings
    - Multi-LLM Support
    - Human-in-the-Loop
    - Supervisor Agent

Everything is implemented in a single file.
"""

# ============================================================
# Imports
# ============================================================

from __future__ import annotations

import os
import sqlite3
import datetime
from pathlib import Path
from typing import TypedDict, List, Optional, Literal

from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.document_loaders import DirectoryLoader

from langchain_community.vectorstores import FAISS

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.documents import Document

from langchain_core.messages import HumanMessage

# OpenAI
from langchain_openai import ChatOpenAI

# Groq
from langchain_groq import ChatGroq

# Ollama
from langchain_ollama import ChatOllama

# ============================================================
# Load Environment Variables
# ============================================================

load_dotenv()

# ============================================================
# Configuration
# ============================================================

LLM_PROVIDER = "ollama"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

OLLAMA_MODEL = "llama3.1"

VECTOR_DB_PATH = "vector_store"

DOCUMENT_FOLDER = "documents"

DATABASE_NAME = "memory.db"

TOP_K = 3

# ============================================================
# Utility Printing
# ============================================================


def print_banner(title: str):
    print("\n")
    print("=" * 70)
    print(title.center(70))
    print("=" * 70)


# ============================================================
# LLM Loader
# ============================================================


def get_llm():
    """
    Returns configured LLM.
    """

    provider = LLM_PROVIDER.lower()

    if provider == "openai":
        return ChatOpenAI(
            model="gpt-4o-mini",
            api_key=OPENAI_API_KEY,
            temperature=0,
        )

    elif provider == "groq":
        return ChatGroq(
            model_name="llama-3.3-70b-versatile",
            api_key=GROQ_API_KEY,
            temperature=0,
        )

    elif provider == "ollama":
        return ChatOllama(
            model=OLLAMA_MODEL,
            temperature=0,
        )

    raise ValueError("Unsupported provider")


llm = get_llm()

# ============================================================
# Company Knowledge Base
# ============================================================


def create_documents():
    """
    Automatically create knowledge base if it does not exist.
    """

    os.makedirs(DOCUMENT_FOLDER, exist_ok=True)

    files = {
        "company_policy.txt": """
ABC Technologies Policies

Refund Policy

Refunds are allowed within 30 days of purchase.

Cancellation Policy

Subscriptions may be cancelled anytime.

Account Policy

Accounts inactive for more than one year may be archived.

SLA

Standard response time:
24 hours.

Priority customers:
4 hours.
""",
        "pricing_guide.txt": """
Pricing Guide

Basic Plan

$15/month

Professional

$49/month

Enterprise

Custom pricing.

Enterprise includes:

Dedicated support

Unlimited users

Priority SLA
""",
        "technical_manual.txt": """
Technical Manual

Login Issues

Reset your password.

Clear browser cache.

Installation

Run installer as administrator.

Upload Errors

Verify internet connection.

Application Crash

Update to latest version.

Restart application.
""",
        "faq.txt": """
Frequently Asked Questions

How do I reset my password?

Use Forgot Password.

How can I upgrade?

Visit Subscription page.

Can I cancel anytime?

Yes.

Can I request refund?

Within 30 days.
"""
    }

    for filename, content in files.items():

        path = Path(DOCUMENT_FOLDER) / filename

        if not path.exists():

            with open(path, "w", encoding="utf8") as f:
                f.write(content.strip())

# ============================================================
# Vector Database
# ============================================================


def build_vector_database():
    """
    Builds FAISS vector database.
    """

    print_banner("Building Vector Database")

    loader = DirectoryLoader(
        DOCUMENT_FOLDER,
        glob="*.txt"
    )

    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )

    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = FAISS.from_documents(
        chunks,
        embeddings,
    )

    return vectordb

# ============================================================
# SQLite Memory
# ============================================================


def initialize_database():
    """
    Creates SQLite memory database.
    """

    conn = sqlite3.connect(DATABASE_NAME)

    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS conversation_history(

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            customer_name TEXT,

            query TEXT,

            response TEXT,

            department TEXT,

            timestamp TEXT
        )
        """
    )

    conn.commit()

    conn.close()

    # ============================================================
# SQLite Memory Functions
# ============================================================

def save_conversation(
    customer_name: str,
    query: str,
    response: str,
    department: str,
):
    """
    Save conversation into SQLite memory.
    """

    conn = sqlite3.connect(DATABASE_NAME)

    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO conversation_history(
            customer_name,
            query,
            response,
            department,
            timestamp
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            customer_name,
            query,
            response,
            department,
            datetime.datetime.now().isoformat(),
        ),
    )

    conn.commit()
    conn.close()


def retrieve_previous(customer_name: str) -> List[tuple]:
    """
    Retrieve previous conversations for a customer.
    """

    conn = sqlite3.connect(DATABASE_NAME)

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT query,
               response,
               department,
               timestamp
        FROM conversation_history
        WHERE customer_name=?
        ORDER BY id DESC
        """,
        (customer_name,),
    )

    rows = cursor.fetchall()

    conn.close()

    return rows


# ============================================================
# Retrieval-Augmented Generation (RAG)
# ============================================================

vector_db = None


def initialize_rag():
    """
    Initializes the FAISS vector database.
    """

    global vector_db

    if vector_db is None:
        vector_db = build_vector_database()


def retrieve_context(query: str) -> str:
    """
    Retrieve the most relevant document chunks.
    """

    global vector_db

    initialize_rag()

    retriever = vector_db.as_retriever(
        search_kwargs={
            "k": TOP_K
        }
    )

    documents = retriever.invoke(query)

    print_banner("Retrieved Context")

    context = []

    for index, document in enumerate(documents, start=1):

        print(f"\nChunk {index}\n")
        print(document.page_content)

        context.append(document.page_content)

    return "\n\n".join(context)


# ============================================================
# LangGraph State Definition
# ============================================================

class CustomerSupportState(TypedDict):
    """
    State shared across the LangGraph workflow.
    """

    customer_name: str

    customer_query: str

    intent: str

    department: str

    retrieved_context: str

    memory_context: str

    requires_human: bool

    approval_status: bool

    draft_response: str

    final_response: str

    conversation_history: List[str]


# ============================================================
# Helper Functions
# ============================================================

INTENT_KEYWORDS = {
    "Sales": [
        "pricing",
        "price",
        "plan",
        "subscription",
        "enterprise",
        "professional",
        "basic",
        "product",
    ],
    "Technical": [
        "login",
        "bug",
        "error",
        "crash",
        "install",
        "installation",
        "configuration",
        "upload",
    ],
    "Billing": [
        "refund",
        "invoice",
        "billing",
        "payment",
        "charge",
        "charged",
        "cancel",
        "subscription cancellation",
    ],
    "Account": [
        "password",
        "profile",
        "activation",
        "deactivation",
        "account",
        "username",
    ],
    "Memory Recall": [
        "previous issue",
        "last issue",
        "previous support issue",
        "remember",
        "history",
    ],
}


def keyword_intent_classifier(query: str) -> str:
    """
    Keyword-based fallback classifier.
    """

    lower_query = query.lower()

    for intent, keywords in INTENT_KEYWORDS.items():

        for keyword in keywords:

            if keyword in lower_query:
                return intent

    return "Technical"


# ============================================================
# Intent Classification Node
# ============================================================

def classify_intent(
    state: CustomerSupportState,
) -> CustomerSupportState:
    """
    Determine customer intent using the configured LLM.
    Falls back to keyword matching if the LLM is unavailable.
    """

    print_banner("Intent Classification")

    query = state["customer_query"]

    lower_query = query.lower()

    # Strong keyword override

    if any(word in lower_query for word in [
        "refund",
        "invoice",
        "billing",
        "payment",
        "charged",
    ]):
        state["intent"] = "Billing"

        print("Detected Intent : Billing")

        return state

    if "password" in lower_query:
        state["intent"] = "Account"

        print("Detected Intent : Account")

        return state

    if any(word in lower_query for word in [
        "login",
        "crash",
        "bug",
        "error",
        "upload",
    ]):
        state["intent"] = "Technical"

        print("Detected Intent : Technical")

        return state

    if any(word in lower_query for word in [
        "pricing",
        "plan",
        "subscription",
    ]):
        state["intent"] = "Sales"

        print("Detected Intent : Sales")

        return state

    if "previous" in lower_query:
        state["intent"] = "Memory Recall"

        print("Detected Intent : Memory Recall")

        return state

    prompt = f"""
You are a customer support intent classifier.

Choose ONLY one of the following:

Sales
Technical
Billing
Account
Memory Recall

Customer Query:
{query}

Return ONLY the intent.
"""

    try:

        response = llm.invoke(
            [HumanMessage(content=prompt)]
        )

        detected = response.content.strip()

    except Exception:

        detected = keyword_intent_classifier(query)

    valid = {
        "Sales",
        "Technical",
        "Billing",
        "Account",
        "Memory Recall",
    }

    if detected not in valid:
        detected = keyword_intent_classifier(query)

    state["intent"] = detected

    print(f"Detected Intent : {detected}")

    return state


# ============================================================
# Conditional Routing
# ============================================================

def routing_function(state: CustomerSupportState) -> str:
    """
    Returns the next LangGraph node.
    """

    intent = state["intent"]

    print_banner("Department Routing")
    print(f"Intent     : {intent}")

    if intent == "Sales":
        state["department"] = "Sales"
        print("Routing    : Sales Agent")
        return "sales_agent"

    if intent == "Technical":
        state["department"] = "Technical"
        print("Routing    : Technical Agent")
        return "technical_agent"

    if intent == "Billing":
        state["department"] = "Billing"
        print("Routing    : Billing Agent")
        return "billing_agent"

    if intent == "Account":
        state["department"] = "Account"
        print("Routing    : Account Agent")
        return "account_agent"

    state["department"] = "Memory"
    print("Routing    : Memory Recall")
    return "memory_recall"

# ============================================================
# Agent Prompt Helper
# ============================================================

def generate_agent_response(
    department: str,
    query: str,
    context: str,
) -> str:
    """
    Generates a response using the configured LLM.
    Falls back to a simple template if the LLM is unavailable.
    """

    prompt = f"""
You are an expert {department} customer support representative for
ABC Technologies.

You are a senior customer support executive.

Use the retrieved context only as reference.

Do NOT repeat the documentation.

Instead answer naturally.

Keep it under 150 words.

Customer Question:
{query}

Retrieved Context:
{context}

Requirements:

- Be professional.
- Be concise.
- Do not hallucinate.
- If the answer is unavailable, clearly state that.
"""

    try:

        response = llm.invoke(
            [HumanMessage(content=prompt)]
        )

        return response.content.strip()

    except Exception:

        return (
            f"{department} Support Response\n\n"
            f"Based on our documentation:\n\n"
            f"{context}"
        )


# ============================================================
# Sales Agent
# ============================================================

def sales_agent(
    state: CustomerSupportState,
) -> CustomerSupportState:
    """
    Handles sales-related customer queries.
    """

    print_banner("Sales Agent")
    state["department"] = "Sales"

    context = retrieve_context(
        state["customer_query"]
    )

    state["retrieved_context"] = context

    response = generate_agent_response(
        "Sales",
        state["customer_query"],
        context,
    )

    state["draft_response"] = response

    return state


# ============================================================
# Technical Support Agent
# ============================================================

def technical_agent(
    state: CustomerSupportState,
) -> CustomerSupportState:
    """
    Handles technical support requests.
    """

    print_banner("Technical Support Agent")
    state["department"] = "Technical"

    context = retrieve_context(
        state["customer_query"]
    )

    state["retrieved_context"] = context

    response = generate_agent_response(
        "Technical",
        state["customer_query"],
        context,
    )

    state["draft_response"] = response

    return state


# ============================================================
# Billing Agent
# ============================================================

def billing_agent(
    state: CustomerSupportState,
) -> CustomerSupportState:
    """
    Handles billing-related requests.
    """

    print_banner("Billing Agent")
    state["department"] = "Billing"

    context = retrieve_context(
        state["customer_query"]
    )

    state["retrieved_context"] = context

    response = generate_agent_response(
        "Billing",
        state["customer_query"],
        context,
    )

    state["draft_response"] = response

    return state


# ============================================================
# Account Agent
# ============================================================

def account_agent(
    state: CustomerSupportState,
) -> CustomerSupportState:
    """
    Handles account-related requests.
    """

    print_banner("Account Agent")
    state["department"] = "Account"

    context = retrieve_context(
        state["customer_query"]
    )

    state["retrieved_context"] = context

    response = generate_agent_response(
        "Account",
        state["customer_query"],
        context,
    )

    state["draft_response"] = response

    return state


# ============================================================
# Memory Recall Agent
# ============================================================

def memory_recall(
    state: CustomerSupportState,
) -> CustomerSupportState:
    """
    Retrieves previous customer issues.
    """

    print_banner("Memory Recall")
    state["department"] = "Memory Recall"

    customer = state["customer_name"]

    history = retrieve_previous(customer)

    if not history:

        memory = "No previous conversations found."

    else:

        memory = ""

        for index, item in enumerate(history, start=1):

            query, response, department, timestamp = item

            memory += (
                f"\nPrevious Support Issue\n"
                f"-----------------------\n"
                f"Department : {department}\n\n"
                f"Issue :\n{query}\n\n"
                f"Resolution :\n{response}\n\n"
                f"Date : {timestamp}\n"
            )

    print(memory)

    state["memory_context"] = memory

    state["draft_response"] = (
        "Here is your previous support history:\n\n"
        + memory
    )

    return state


# ============================================================
# Memory Update Node
# ============================================================

def update_memory(
    state: CustomerSupportState,
) -> CustomerSupportState:
    """
    Saves completed conversations into SQLite memory.
    Also extracts customer names when provided.
    """

    print_banner("Memory Update")

    query = state["customer_query"]

    customer_name = state["customer_name"]

    lower_query = query.lower()

    if "my name is" in lower_query:

        try:

            extracted = (
                query.lower()
                .split("my name is", 1)[1]
                .strip()
            )

            extracted = extracted.split(".")[0]
            extracted = extracted.split(",")[0]

            customer_name = extracted.title()

            state["customer_name"] = customer_name

            print(f"Detected Customer Name : {customer_name}")

        except Exception:

            pass

    if state["intent"] != "Memory Recall":

        save_conversation(
            customer_name=customer_name,
            query=query,
            response=state["draft_response"],
            department=state["department"],
        )

    previous = retrieve_previous(customer_name)

    state["conversation_history"] = [
        row[0] for row in previous
    ]

    return state


# ============================================================
# High Risk Detection
# ============================================================

HIGH_RISK_KEYWORDS = [

    "refund",

    "cancel",

    "cancellation",

    "account closure",

    "close account",

    "compensation",

    "escalation",

    "escalate",
]


def high_risk_check(
    state: CustomerSupportState,
) -> CustomerSupportState:
    """
    Detect whether human approval is required.
    """

    print_banner("High Risk Detection")

    query = state["customer_query"].lower()

    state["requires_human"] = False

    for keyword in HIGH_RISK_KEYWORDS:

        if keyword in query:

            state["requires_human"] = True

            break

    print(
        f"Requires Human Approval : "
        f"{state['requires_human']}"
    )

    return state

# ============================================================
# Human Approval Node
# ============================================================

def human_approval(
    state: CustomerSupportState,
) -> CustomerSupportState:
    """
    Human-In-The-Loop approval.
    """

    print_banner("Human Approval")

    if not state["requires_human"]:

        state["approval_status"] = True

        print("Approval not required.")

        return state

    while True:

        decision = input(
            "Approve this request? (Y/N): "
        ).strip().upper()

        if decision in {"Y", "YES"}:

            state["approval_status"] = True

            print("Request Approved.")

            break

        elif decision in {"N", "NO"}:

            state["approval_status"] = False

            print("Request Rejected.")

            state["final_response"] = (
                "Your request requires human approval "
                "and has been rejected."
            )

            break

        else:

            print("Invalid input. Please enter Y or N.")

    return state


# ============================================================
# Supervisor Agent
# ============================================================

def supervisor(
    state: CustomerSupportState,
) -> CustomerSupportState:
    """
    Reviews and improves the generated response.
    """

    print_banner("Supervisor Agent")

    if not state["approval_status"]:

        return state

    prompt = f"""
You are the Customer Support Supervisor.

Review the following response.

Ensure:

- Professional tone
- Correct grammar
- No hallucinations
- Clear wording
- Customer-friendly

Customer Query:

{state['customer_query']}

Draft Response:

{state['draft_response']}

Return only the improved response.
"""

    try:

        response = llm.invoke(
            [
                HumanMessage(content=prompt)
            ]
        )

        state["final_response"] = (
            response.content.strip()
        )

    except Exception:

        state["final_response"] = (
            state["draft_response"]
        )

    print("\nSupervisor Response\n")

    print(state["final_response"])

    return state


# ============================================================
# Final Response Node
# ============================================================

def final_response_node(
    state: CustomerSupportState,
) -> CustomerSupportState:
    """
    Displays the final customer response.
    """

    print_banner("Final Response")

    print(state["final_response"])

    return state


# ============================================================
# LangGraph Workflow
# ============================================================

def build_graph():
    """
    Build the customer support workflow.
    """

    workflow = StateGraph(
        CustomerSupportState
    )

    workflow.add_node(
        "intent_classification",
        classify_intent,
    )

    workflow.add_node(
        "sales_agent",
        sales_agent,
    )

    workflow.add_node(
        "technical_agent",
        technical_agent,
    )

    workflow.add_node(
        "billing_agent",
        billing_agent,
    )

    workflow.add_node(
        "account_agent",
        account_agent,
    )

    workflow.add_node(
        "memory_recall",
        memory_recall,
    )

    workflow.add_node(
        "memory_update",
        update_memory,
    )

    workflow.add_node(
        "risk_check",
        high_risk_check,
    )

    workflow.add_node(
        "human_approval",
        human_approval,
    )

    workflow.add_node(
        "supervisor",
        supervisor,
    )

    workflow.add_node(
        "final_response",
        final_response_node,
    )

    workflow.add_edge(
        START,
        "intent_classification",
    )

    workflow.add_conditional_edges(
        "intent_classification",
        routing_function,
        {
            "sales_agent": "sales_agent",
            "technical_agent": "technical_agent",
            "billing_agent": "billing_agent",
            "account_agent": "account_agent",
            "memory_recall": "memory_recall",
        },
    )

    workflow.add_edge(
        "sales_agent",
        "memory_update",
    )

    workflow.add_edge(
        "technical_agent",
        "memory_update",
    )

    workflow.add_edge(
        "billing_agent",
        "memory_update",
    )

    workflow.add_edge(
        "account_agent",
        "memory_update",
    )

    workflow.add_edge(
        "memory_recall",
        "memory_update",
    )

    workflow.add_edge(
        "memory_update",
        "risk_check",
    )

    workflow.add_edge(
        "risk_check",
        "human_approval",
    )

    workflow.add_edge(
        "human_approval",
        "supervisor",
    )

    workflow.add_edge(
        "supervisor",
        "final_response",
    )

    workflow.add_edge(
        "final_response",
        END,
    )

    return workflow.compile()


# ============================================================
# Workflow Visualization
# ============================================================

def save_workflow():
    """
    Save Mermaid workflow diagram.
    """

    mermaid = """
graph TD

START --> IntentClassification

IntentClassification --> Routing

Routing --> Sales

Routing --> Technical

Routing --> Billing

Routing --> Account

Routing --> MemoryRecall

Sales --> Memory

Technical --> Memory

Billing --> Memory

Account --> Memory

MemoryRecall --> Memory

Memory --> RiskCheck

RiskCheck --> HumanApproval

HumanApproval --> Supervisor

Supervisor --> FinalResponse

FinalResponse --> END
"""

    with open(
        "workflow.md",
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            "# Workflow Diagram\n\n"
        )

        file.write("```mermaid\n")

        file.write(mermaid)

        file.write("\n```")

    print_banner("Workflow")

    print(
        "workflow.md generated successfully."
    )



# ============================================================
# Query Runner
# ============================================================

def run_query(
    graph,
    customer_name: str,
    query: str,
):
    """
    Execute one customer support request.
    """

    print("\n")
    print("#" * 80)
    print("NEW CUSTOMER QUERY")
    print("#" * 80)

    print(f"Customer : {customer_name}")
    print(f"Query    : {query}")

    initial_state: CustomerSupportState = {
        "customer_name": customer_name,
        "customer_query": query,
        "intent": "",
        "department": "",
        "retrieved_context": "",
        "memory_context": "",
        "requires_human": False,
        "approval_status": True,
        "draft_response": "",
        "final_response": "",
        "conversation_history": [],
    }

    final_state = graph.invoke(initial_state)

    print_banner("Workflow Completed")

    print(f"Department : {final_state['department']}")

    print(f"Intent     : {final_state['intent']}")

    print("\nFinal Response\n")

    print(final_state["final_response"])

    return final_state


# ============================================================
# Demonstration
# ============================================================

def demonstration(graph):
    """
    Automatically execute all required demonstration queries.
    """

    print_banner("AUTOMATIC DEMONSTRATION")

    # --------------------------------------------------------

    run_query(
        graph,
        customer_name="Customer1",
        query="What are the pricing plans available for your software?",
    )

    # --------------------------------------------------------

    run_query(
        graph,
        customer_name="Customer2",
        query="I forgot my account password.",
    )

    # --------------------------------------------------------

    run_query(
        graph,
        customer_name="Customer3",
        query="My application crashes whenever I upload a file.",
    )

    # --------------------------------------------------------

    print_banner(
        "Refund Demonstration (Human Approval Required)"
    )

    run_query(
        graph,
        customer_name="Customer4",
        query="I need a refund for my annual subscription.",
    )

    # --------------------------------------------------------

    run_query(
        graph,
        customer_name="David",
        query="My name is David. I have a billing issue.",
    )

    run_query(
        graph,
        customer_name="David",
        query="What was my previous support issue?",
    )


# ============================================================
# Initialization
# ============================================================

def initialize_system():
    """
    Prepare the entire project.
    """

    print_banner("Initializing Customer Support System")

    create_documents()

    initialize_database()

    initialize_rag()

    save_workflow()

    print("Initialization Complete.")


# ============================================================
# Main
# ============================================================

def main():
    """
    Program entry point.
    """

    initialize_system()

    print_banner("Compiling LangGraph")

    graph = build_graph()

    print("Graph compiled successfully.")

    demonstration(graph)


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    main()