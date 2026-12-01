# Legacy LlamaIndex Multi-Agent Architecture

> **Legacy reference:** This document describes the separate LlamaIndex implementation in
> `agents/multi_agent.py`. It is not the architecture used by the current three live-model
> notebooks. The current notebooks use LangGraph and implement Single Agent, Supervisor, and
> Swarm architectures through `agents/live.py`.

## Overview

The legacy implementation coordinates four focused specialist agents through a supervisor.
Each specialist receives the deterministic finance tools relevant to its responsibility.
Tool outputs remain the source of truth for numeric results.

```mermaid
flowchart TD
    U[User request] --> S[SmartSpend Supervisor]
    S --> E[Expense Analyst]
    S --> B[Budget Agent]
    S --> A[Anomaly Investigator]
    S --> P[Savings & Planning Agent]
    E --> T[Transaction and summary tools]
    B --> BT[Budget tools]
    A --> AT[Anomaly detection tool]
    P --> ST[Savings calculation tool]
    E --> S
    B --> S
    A --> S
    P --> S
    S --> R[Combined response]
```

## Responsibilities

- **Expense Analyst:** ingestion, categorization and summaries.
- **Budget Agent:** budget management and status analysis.
- **Anomaly Investigator:** unusual/duplicate flags, with careful non-fraud wording.
- **Savings & Planning Agent:** calculations for savings-rate targets and reduction plans.
- **Supervisor:** task decomposition, specialist selection and synthesis.

## Running this legacy implementation

This module is separate from the current LangGraph notebook workflow. Its dependencies are
listed in the legacy `requirements.txt`; the current notebooks use
`requirements-notebooks.txt`.

The builder expects LlamaIndex-compatible finance tools with the names listed in
`agents/multi_agent.py`. It does not automatically connect to the current LangGraph tools
or notebook graph.

Example integration shape:

```python
from agents.multi_agent import build_multi_agent_system

system = build_multi_agent_system(llm, smartspend_tools)
supervisor = system["supervisor"]
supervisor_ctx = system["supervisor_context"]

result = await supervisor.run(
    "Analyze my spending, review budget risk, check anomalies and suggest a savings plan.",
    ctx=supervisor_ctx,
)
print(result)
```

This is an optional legacy integration reference, not a claim that the current notebooks
execute this LlamaIndex workflow.
