# Workflow Diagram

```mermaid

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

```