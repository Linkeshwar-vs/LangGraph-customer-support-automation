# AI-Powered Customer Support Automation using LangGraph

---

# Overview

This project implements an enterprise-style AI Customer Support Automation System using **LangGraph**.

The system simulates a real SaaS company support workflow where customer requests are intelligently routed to specialized support departments while leveraging Retrieval-Augmented Generation (RAG), SQLite memory, and Human-in-the-Loop approval.

The workflow demonstrates how modern AI agents can automate customer service while maintaining safety and supervision.

---

# Features

- LangGraph workflow
- Intent Classification
- Conditional Routing
- Specialized Department Agents
- Retrieval Augmented Generation (RAG)
- SQLite Conversation Memory
- Human-in-the-Loop Approval
- Supervisor Agent
- Multi-LLM Support
- Automatic Knowledge Base Creation
- Automatic Vector Database Creation
- Workflow Visualization

---

# Architecture

```
Customer Query
      │
      ▼
Intent Classification
      │
      ▼
Conditional Router
      │
 ┌────┼────┬─────┬────┐
 │    │    │     │    │
 ▼    ▼    ▼     ▼    ▼
Sales Tech Billing Account Memory
 │      │      │      │
 └──────┴──────┴──────┘
          │
          ▼
      RAG Retrieval
          │
          ▼
    SQLite Memory
          │
          ▼
 High Risk Detection
          │
          ▼
 Human Approval
          │
          ▼
 Supervisor Agent
          │
          ▼
 Final Response
```

---

# Project Flow

1. Customer asks question

2. Intent Classification

3. Conditional Routing

4. Department Agent

5. Retrieve company knowledge

6. Update memory

7. Check high-risk operations

8. Human Approval

9. Supervisor validation

10. Final response generation

---

# Support Departments

### Sales

- Pricing
- Plans
- Products

### Technical

- Login
- Installation
- Bugs
- Configuration

### Billing

- Refund
- Invoice
- Payment
- Subscription

### Account

- Password
- Activation
- Profile
- Account Settings

---

# Knowledge Base

Automatically creates:

```
documents/

company_policy.txt

pricing_guide.txt

technical_manual.txt

faq.txt
```

---

# Memory

SQLite database:

```
memory.db
```

Stores:

- Customer Name

- Previous Queries

- Responses

- Department

- Timestamp

---

# Human Approval

Required for:

- Refund

- Cancellation

- Compensation

- Account Closure

- Escalation

---

# Multi-LLM Support

Supported providers:

- OpenAI

- Groq

- Ollama

Simply modify:

```python
LLM_PROVIDER = "groq"
```

or

```python
LLM_PROVIDER = "openai"
```

or

```python
LLM_PROVIDER = "ollama"
```

---

# Installation

```bash
pip install -r requirements.txt
```

---

# Run

```bash
python src.py
```

---

# Expected Demonstrations

The project automatically demonstrates:

- Pricing query

- Password reset

- Technical crash

- Refund approval

- Memory recall

---

# Folder Structure

```
project/

src.py

requirements.txt

README.md

workflow.md

documents/

memory.db
```

---

# Future Improvements

- Web UI

- FastAPI Integration

- Streamlit Dashboard

- Multi-user Sessions

- Redis Memory

- PostgreSQL

- LangSmith Tracing

- Email Notifications

- Ticket Generation

- CRM Integration

---

# Technologies Used

- Python

- LangGraph

- LangChain

- SQLite

- HuggingFace Embeddings

- FAISS

- OpenAI

- Groq

- Ollama

---

# License

Educational Project

Suitable for university submission.