# SmartSpend

**One synthetic ledger. Three ways for agents to coordinate.**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Jupyter notebooks](https://img.shields.io/badge/Jupyter-3%20architectures-F37626?logo=jupyter&logoColor=white)
![Synthetic data](https://img.shields.io/badge/Data-synthetic-18794E)
![Local policy](https://img.shields.io/badge/Policy-local%20and%20deterministic-455A64)

SmartSpend reads and categorizes CSV transactions, summarizes income and spending by period, manages category budgets, flags possible duplicate and outlier charges, and calculates savings plans. All three portfolio implementations use the same seven finance tools, request schema, response renderer, transaction dataset and correctness assertions. Their structured requests and deterministic policies make routing decisions observable and reproducible. The repository also retains the original natural-language Qwen3/Ollama notebook and LlamaIndex supervisor.

[Notebooks](#notebooks) · [Architecture](#architecture) · [Verified results](#verified-results) · [Setup](#setup) · [Repository layout](#repository-layout)

## Notebooks

Open any notebook and run it independently. Each contains a diagram, actual replies, tool and routing traces, assertions, and a benchmark.

| Architecture | GitHub | Google Colab |
| --- | --- | --- |
| Single Agent | [Notebook](single_agent/SmartSpend.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/farida596/smartspend-ai-agent/blob/main/single_agent/SmartSpend.ipynb) |
| Supervisor Multi-Agent System | [Notebook](supervisor/SmartSpend.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/farida596/smartspend-ai-agent/blob/main/supervisor/SmartSpend.ipynb) |
| Swarm Multi-Agent System | [Notebook](swarm/SmartSpend.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/farida596/smartspend-ai-agent/blob/main/swarm/SmartSpend.ipynb) |

## Architecture

### Single Agent

One generalist resolves dependencies, selects the next goal and can call any finance tool. All decisions are visible in one trace, while all capabilities share the same agent.

```mermaid
flowchart LR
    U[User] --> G[Generalist]
    G <--> T[Seven finance tools]
    G --> R[Reply]
```

### Supervisor Multi-Agent System

A central supervisor dispatches work to specialists with bounded responsibilities. Specialists return their facts and control to the supervisor. The supervisor can delegate multiple times per turn and owns completion.

```mermaid
flowchart LR
    U[User] --> S[Supervisor]
    S <--> E[Expense]
    S <--> B[Budget]
    S <--> A[Anomaly]
    S <--> P[Savings]
    E & B & A & P <--> T[Finance tools]
    S --> R[Reply]
```

### Swarm Multi-Agent System

The first eligible specialist receives the turn. Each active specialist decides which eligible peer receives control next. The same turn carries pending goals and tool facts. A progress bound guards the handoff chain. The path below shows the combined scenario. Other scenarios enter through different specialists or follow different paths.

```mermaid
flowchart LR
    U[User] --> E[Expense]
    E -->|handoff| B[Budget]
    B -->|handoff| A[Anomaly]
    A -->|handoff| P[Savings]
    E & B & A & P <--> T[Finance tools]
    P --> R[Reply]
```

## Verified results

Recorded in the [Single Agent notebook](single_agent/SmartSpend.ipynb) on Python 3.12.5 (Windows). Each notebook also saves its own benchmark.

| Architecture | Agents | Correct scenarios | Finance calls | Delegations / returns | Peer handoffs | Median suite (ms) | P90 suite (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single Agent | 1 | 11/11 | 18 | 0 / 0 | 0 | 114.515 | 143.181 |
| Supervisor | 5 | 11/11 | 18 | 18 / 16 | 0 | 118.457 | 143.805 |
| Swarm | 4 | 11/11 | 18 | 0 / 0 | 9 | 112.606 | 130.499 |

The benchmark times the same sequential conversation for every architecture. Each run starts with a fresh ledger and budget session, so the first turn parses the CSV and later turns exercise memory. There is one untimed warm-up per architecture and 15 timed repetitions in rotating order. Latency covers the full conversation including tool execution. It excludes kernel startup and any model inference. Finance calls include attempted calls that returned expected errors. Routing counts describe the measured workload and the coordination each design requires. Small timing differences can vary with the runtime.

The three implementations validated **42 synthetic transactions**, **$4,850.00 income**, **$4,361.39 expenses**, **$488.61 savings**, **four exceeded budget categories**, and **four anomaly flags**. The 25% target required reducing monthly expenses by **$723.89**. The same checks also exercise a partial date range, a follow-up using session state, missing data, invalid inputs and a payment refusal. Anomaly flags identify items for review.

## Setup

### Google Colab

Open one of the Colab links and select **Runtime → Run all**. The setup cell clones the repository and installs the pinned pandas version when run outside a checkout. The portfolio notebooks require a CPU runtime and no API credentials.

### Local execution

Use Python 3.12 in a virtual environment. From the repository root, install the pinned notebook dependencies and execute all three notebooks in fresh kernels:

```bash
python -m pip install -r requirements-notebooks.txt
python scripts/execute_notebooks.py
python -m unittest discover -s tests
```

Use `--only single`, `--only supervisor`, or `--only swarm` to regenerate one notebook. In an existing Jupyter interface, open a notebook with the same environment and select **Run All**.

The original [Qwen3/Ollama notebook](notebooks/SmartSpend_Agent_%281%29%20%281%29.ipynb) and [LlamaIndex integration guide](README_MULTI_AGENT.md) remain available for natural-language experimentation. They use `requirements.txt` and an Ollama runtime with `qwen3:4b`. The verified comparison above uses the local structured policy.

## Repository layout

| Path | Purpose |
| --- | --- |
| `single_agent/`, `supervisor/`, `swarm/` | Executed portfolio notebooks |
| `agents/finance.py` | Seven finance tools from the original notebook with per-session state |
| `agents/portfolio.py` | Single, supervisor and peer orchestration |
| `agents/evaluation.py` | Shared scenarios, assertions and benchmark |
| `data/transactions.csv` | Synthetic October 2026 bank export |
| `scripts/execute_notebooks.py` | Fresh-kernel generation and execution |
| `tests/` | Portfolio regressions and original supervisor structural tests |
| `notebooks/`, `agents/multi_agent.py` | Original Ollama notebook and LlamaIndex supervisor |

The finance tools apply keyword categorization and heuristic anomaly detection. Budgets and conversation state live in memory. Keep bank exports and related notebook outputs out of Git. Configure any credentials for optional integrations in environment variables or a runtime secret store. The portfolio runs use only the bundled synthetic ledger.
