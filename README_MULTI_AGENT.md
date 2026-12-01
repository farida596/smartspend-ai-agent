# SmartSpend: Legacy LlamaIndex Multi-Agent Upgrade

> **Legacy implementation:** This optional architecture is implemented separately in
> `agents/multi_agent.py` using LlamaIndex FunctionAgent. It is not the current multi-agent
> architecture used by the three live-model notebooks.

The legacy supervisor coordinates four focused specialists while reusing deterministic
Python finance tools:

- Expense Analyst
- Budget Agent
- Anomaly Investigator
- Savings & Planning Agent

See [legacy architecture documentation](docs/architecture.md) and
`agents/multi_agent.py`.

Install its dependencies from `requirements.txt`. The current LangGraph notebooks use
`requirements-notebooks.txt` instead.

The structural tests check specialist definitions and safety prompts; they do not constitute
a live end-to-end validation of this legacy LlamaIndex workflow.
