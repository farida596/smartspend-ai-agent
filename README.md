# SmartSpend

**One synthetic ledger. Three model-directed ways to coordinate.**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-3%20architectures-F37626?logo=jupyter&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)
![Synthetic data](https://img.shields.io/badge/Data-synthetic-18794E)

SmartSpend categorizes transactions, reviews budgets, flags possible duplicate or unusually large purchases, and calculates savings plans. A live language model selects tools and writes the answers. The shared Python finance functions perform the calculations. The original deterministic runner and Qwen3/LlamaIndex notebook remain available for comparison.

[Notebooks](#notebooks) · [Architecture](#architecture) · [Verified results](#verified-results) · [Setup](#setup) · [Repository layout](#repository-layout)

## Notebooks

| Architecture | GitHub | Google Colab |
| --- | --- | --- |
| Single Agent | [Notebook](single_agent/SmartSpend.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/farida596/smartspend-ai-agent/blob/main/single_agent/SmartSpend.ipynb) |
| Supervisor Multi-Agent System | [Notebook](supervisor/SmartSpend.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/farida596/smartspend-ai-agent/blob/main/supervisor/SmartSpend.ipynb) |
| Swarm Multi-Agent System | [Notebook](swarm/SmartSpend.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/farida596/smartspend-ai-agent/blob/main/swarm/SmartSpend.ipynb) |

## Architecture

### Single Agent

`create_agent` gives one model access to all seven finance tools. The same agent reads the results and replies to the user. This has the fewest roles and one place to inspect tool selection.

```mermaid
flowchart LR
    U[User] --> A[Generalist LLM]
    A <--> T[Finance tools]
    A --> R[Reply]
```

### Supervisor Multi-Agent System

`create_supervisor` gives a supervisor delegation tools. The supervisor chooses a specialist, receives its result, and decides what remains. This introduces a central control point and a return step for each delegation.

```mermaid
flowchart LR
    U[User] --> S[Supervisor LLM]
    S <-->|Delegate and return| L[Ledger]
    S <-->|Delegate and return| B[Budget]
    S <-->|Delegate and return| A[Anomaly]
    S <-->|Delegate and return| P[Savings]
    L & B & A & P <--> T[Finance tools]
    S --> R[Reply]
```

### Swarm Multi-Agent System

`create_swarm` combines specialists that own explicit `create_handoff_tool` tools. Peers pass control directly and the last one can reply. The checkpointer preserves `active_agent` for the next turn. This introduces more possible routes, so the notebook checks that handoffs happen and bounds the graph's steps.

```mermaid
flowchart LR
    U[User] --> X[Resume active specialist]
    X --> L[Ledger]
    X --> B[Budget]
    X --> A[Anomaly]
    X --> P[Savings]
    L <-->|Handoff| B
    B <-->|Handoff| A
    A <-->|Handoff| P
    L & B & A & P <--> T[Finance tools]
    L & B & A & P --> R[Reply]
```

The swarm diagram illustrates example peer routes. Each specialist has a handoff tool for each of the other specialists.

## Verified results

<!-- LIVE RESULTS START -->
Model used across these runs: `openai-compatible / smartspend-qwen`.

| Architecture | Correct | LLM calls | Finance calls | Transfers / returns | Full suite (s) | Median turn (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single Agent | 9/11 | 28 | 17 | 0 / 0 | 353.138 | 32.630 |
| Supervisor | 5/11 | 42 | 11 | 10 / 10 | 939.201 | 53.119 |
| Swarm | 7/11 | 28 | 10 | 7 / 0 | 763.414 | 43.027 |
<!-- LIVE RESULTS END -->

Each measured run uses the same model configuration, CSV and 11 natural-language prompts. The suite includes a partial date range, budget setup and follow-up, anomaly review, a compound query, invalid input, missing data and requests the agent should decline. The scorer checks expected tool calls, expected reply facts, and expected tool errors. It reports misses alongside the actual replies. It does not use another model to grade them. A pass means those checks passed, and a completed turn can still miss one or more checks.

Timing includes graph execution, model generation and finance calls from one warmed-up conversation per architecture. It excludes startup, the tool probe and the memory demonstration. Model call counts come from chat callbacks. Finance calls exclude delegation and handoff tools, which are counted separately. Timing reflects the runtime and model used and can differ across machines.

The independent tool tests check the bundled ledger contains **42 synthetic transactions**, **$4,850.00 income**, **$4,361.39 expenses**, and **$488.61 savings**. A **25%** savings target requires a **$723.89** monthly cut.

## Setup

### Local Jupyter or command line

Use Python 3.12 in a virtual environment. Start [Ollama](https://ollama.com/) and keep it running, then install the dependencies and pull the model.

```bash
python -m pip install -r requirements-notebooks.txt
ollama pull qwen3:4b-instruct-2507-q4_K_M
python -m unittest discover -s tests -v
python scripts/execute_notebooks.py
python scripts/verify_live_outputs.py --update-readme
```

Open any notebook inside the repository and select **Run All**, or pass `--only single`, `--only supervisor` or `--only swarm` to the execution script.

Set `SMARTSPEND_PROVIDER=openai-compatible`, `SMARTSPEND_BASE_URL` and `SMARTSPEND_MODEL` to use a tool-capable compatible server such as llama.cpp. Only set `SMARTSPEND_API_KEY` if that endpoint requires a key. Default settings use Ollama on localhost. Compare architectures with one model and provider configuration.

### Google Colab

Authorize a secret named `GROQ_API_KEY` in Colab, then run all cells. The setup cell clones the repository when needed and installs the pinned notebook dependencies. The Colab default is Groq; set `SMARTSPEND_PROVIDER` and `SMARTSPEND_MODEL` before the setup cell to choose another supported runtime.

The finance tools are read-only except for budget settings held in the conversation. They use only the bundled synthetic CSV. Never include private statements or API keys in the repository.

## Repository layout

| Path | Purpose |
| --- | --- |
| `single_agent/`, `supervisor/`, `swarm/` | Architecture notebooks |
| `agents/live.py` | Chat-model adapters, specialist prompts, graph construction and traces |
| `agents/live_evaluation.py` | Shared prompts, scoring, measurement and memory demo |
| `agents/finance.py`, `data/transactions.csv` | Shared finance engine and synthetic data |
| `scripts/`, `.github/workflows/live-notebooks.yml` | Notebook execution and verification |
| `tests/` | Finance, baseline and response-scoring regressions |
| `agents/portfolio.py`, `agents/evaluation.py` | Original deterministic baseline |
| `notebooks/`, `agents/multi_agent.py` | [Original Qwen3/Ollama notebook](notebooks/SmartSpend_Agent_%281%29%20%281%29.ipynb) and LlamaIndex supervisor |
