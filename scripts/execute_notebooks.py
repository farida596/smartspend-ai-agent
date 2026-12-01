"""Generate and execute the three portfolio notebooks in fresh Jupyter kernels."""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from string import Template

import nbformat as nbf
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = {
    "single": (
        "single_agent", "Single Agent",
        "One agent selects each ready goal, calls all required finance tools, and builds the reply.",
        "User → Generalist ⇄ Finance tools\n          ↓\n        Reply",
        """flowchart LR
    U[User] --> G[Generalist]
    G <--> T[Seven finance tools]
    G --> R[Reply]""",
    ),
    "supervisor": (
        "supervisor", "Supervisor Multi-Agent System",
        "A central supervisor retains control. Specialists resolve goals within their domains, then return control and facts to the supervisor.",
        "User → Supervisor ⇄ Expense, Budget, Anomaly, Savings\n           ↓                         ⇅\n         Reply                  Finance tools",
        """flowchart LR
    U[User] --> S[Supervisor]
    S <--> E[Expense]
    S <--> B[Budget]
    S <--> A[Anomaly]
    S <--> P[Savings]
    E & B & A & P <--> T[Finance tools]
    S --> R[Reply]""",
    ),
    "swarm": (
        "swarm", "Swarm Multi-Agent System",
        "The first ready domain receives the request. Each active peer handles its own ready goals, then selects and calls the next eligible peer. The last peer completes the turn.",
        "Example combined review\nUser → Expense → Budget → Anomaly → Savings → Reply\n         ⇅         ⇅         ⇅         ⇅\n                    Finance tools",
        """flowchart LR
    U[User] --> E[Expense]
    E -->|handoff| B[Budget]
    B -->|handoff| A[Anomaly]
    A -->|handoff| P[Savings]
    E & B & A & P <--> T[Finance tools]
    P --> R[Reply]""",
    ),
}
SETUP = """from pathlib import Path
import importlib.metadata
import subprocess
import sys

here = Path.cwd()
root = next((p for p in (here, *here.parents)
             if (p / 'agents' / 'portfolio.py').is_file()
             and (p / 'data' / 'transactions.csv').is_file()), None)
if root is None and 'google.colab' in sys.modules:
    root = here / 'smartspend-ai-agent'
    if not (root / 'agents' / 'portfolio.py').is_file():
        subprocess.run(['git', 'clone', '--depth', '1', '--branch', 'main',
                        'https://github.com/farida596/smartspend-ai-agent.git', str(root)],
                       check=True, timeout=120)
    subprocess.run([sys.executable, '-m', 'pip', 'install', 'pandas==3.0.3'],
                   check=True, timeout=180)
if root is None:
    raise RuntimeError('Open this notebook from a SmartSpend checkout or use its Colab link.')
sys.path.insert(0, str(root))
print(f'Python {sys.version.split()[0]} | pandas {importlib.metadata.version("pandas")}')
print('Policy: deterministic, local, and credential-free')
"""
RUN = """results = run_suite(architecture, data)
for scenario, result in results.items():
    print(f'{scenario}\\n{result.answer}')
    print('Trace:', ' | '.join(f'{source} → {event} → {target}'
                              for event, source, target in result.trace) or 'no actions')
    print()
"""
COMPARE = """import json

validate(results, architecture, data)
print(f'PASS — {len(results)} evaluation scenarios and additional validation checks')
metrics = benchmark(tuple(LABELS), data)
for mode, row in metrics.items():
    print(mode, json.dumps({'agents': LABELS[mode][1], **row}))
"""


def build(name, config):
    folder, title, explanation, diagram, mermaid = config
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [
        md(f"# SmartSpend | {title}\n\n{explanation}\n\n"
           "This notebook uses the shared synthetic October 2026 ledger and the same seven tools, "
           "structured user intents, response renderer and correctness assertions as the other notebooks. "
           "The policy makes decisions locally without a model or API credentials."),
        md("## Architecture\n\n```mermaid\n" + mermaid + "\n```"),
        code(f"print({diagram!r})"),
        md("## Setup and dataset\n\nOpen inside the repository or launch the GitHub notebook in Colab."),
        code(SETUP),
        code(f"""import hashlib

from agents.evaluation import DATA, SCENARIOS, benchmark, run_suite, validate
from agents.portfolio import LABELS, Request, Session

architecture = {name!r}
data = DATA.read_text(encoding='utf-8')
print('Synthetic CSV rows:', len(data.splitlines()) - 1)
print('Normalized CSV SHA-256:', hashlib.sha256(data.encode()).hexdigest())
print('Scenarios:', ', '.join(SCENARIOS))"""),
        md("## Agent responses and execution traces\n\nThe evaluation uses one conversation so budget "
           "and savings follow-ups reuse session state. Use `Session(data).ask(architecture, Request(...))` "
           "for a custom turn."),
        code(RUN),
        md("## Assertions and benchmark\n\nOne untimed warm-up and 15 measured suites per architecture. "
           "Each timed suite starts with a fresh session. Wall time includes CSV parsing, financial tools "
           "and orchestration. Timing excludes kernel startup. Call counts include failed finance calls "
           "and exclude orchestration events. Errors expected by the test count as correct."),
        code(COMPARE),
    ]
    for index, cell in enumerate(cells):
        cell.id = f"{name}-{index:02d}"
    return folder, nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=NOTEBOOKS)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        kernel = Path(temporary) / "smartspend"
        kernel.mkdir()
        (kernel / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}",
                     "--HistoryManager.enabled=False"],
            "env": {"IPYTHONDIR": str(Path(temporary) / "ipython")},
            "display_name": "SmartSpend Python", "language": "python",
        }), encoding="utf-8")
        manager = KernelSpecManager(kernel_dirs=[temporary])
        executed = []
        for name in ([args.only] if args.only else NOTEBOOKS):
            folder, notebook = build(name, NOTEBOOKS[name])
            path = ROOT / folder / "SmartSpend.ipynb"
            path.parent.mkdir(exist_ok=True)
            print(f"Executing {path.relative_to(ROOT)}", flush=True)
            kernel_manager = AsyncKernelManager(kernel_name="smartspend", kernel_spec_manager=manager)
            NotebookClient(notebook, km=kernel_manager, timeout=120,
                           resources={"metadata": {"path": str(path.parent)}}).execute()
            nbf.validate(notebook)
            assert all(cell.execution_count is not None and cell.outputs
                       for cell in notebook.cells if cell.cell_type == "code")
            executed.append((path, notebook))
        for path, notebook in executed:
            nbf.write(notebook, path)


if __name__ == "__main__":
    main()
