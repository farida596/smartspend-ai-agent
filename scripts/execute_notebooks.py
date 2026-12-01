"""Build and execute SmartSpend's three live-model notebooks in fresh kernels."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager
import nbformat as nbf
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = {
    "single": ("single_agent", "Single Agent",
               "One LLM sees all seven finance tools, works through tool results and answers."),
    "supervisor": (
        "supervisor", "Supervisor Multi-Agent System",
        "One supervisor LLM delegates to finance specialists. Specialists return control and "
        "the supervisor writes the final answer.",
    ),
    "swarm": (
        "swarm", "Swarm Multi-Agent System",
        "Each specialist owns peer handoff tools. The receiving specialist can finish the turn, "
        "and the checkpointer remembers the active specialist across turns.",
    ),
}

SETUP = """from pathlib import Path
import hashlib
import os
import subprocess
import sys

here = Path.cwd()
root = next((p for p in (here, *here.parents)
             if (p / 'agents' / 'live.py').is_file()), None)
in_colab = 'google.colab' in sys.modules
if root is None and in_colab:
    root = here / 'smartspend-ai-agent'
    if not (root / 'agents' / 'live.py').is_file():
        subprocess.run(['git', 'clone', '--depth', '1', '--branch', 'main',
                        'https://github.com/farida596/smartspend-ai-agent.git', str(root)],
                       check=True, timeout=120)
if root is None:
    raise RuntimeError('Open this notebook inside the SmartSpend checkout.')
if in_colab:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                    '-r', str(root / 'requirements-notebooks.txt')], check=True, timeout=300)
    os.environ.setdefault('SMARTSPEND_PROVIDER', 'groq')
sys.path.insert(0, str(root))
from agents.evaluation import DATA
from agents.live import ROLES, RULES, build_graph, finance_tools, make_model
from agents.live_evaluation import demonstrate_memory, evaluate, summarize

data = DATA.read_text(encoding='utf-8')
model, provider, model_name = make_model()
print(f'Model: {provider} / {model_name}')
print(f'Synthetic rows: {len(data.splitlines()) - 1}')
print(f'Normalized CSV SHA-256: {hashlib.sha256(data.encode()).hexdigest()}')"""

MAKE = """tools = finance_tools(data)
print(RULES)
for role, (description, names) in ROLES.items():
    print(f'{role}: {description} Tools: {", ".join(names)}')
graph = build_graph(architecture, model, tools)
from IPython.display import Markdown, display
diagram = graph.get_graph().draw_mermaid()
display(Markdown('```mermaid\\n' + diagram + '\\n```'))
print(diagram)"""

WARM = """# Separate graph and state. Neither this probe nor model startup is timed.
warm_tools = finance_tools(data)
warm_graph = build_graph(architecture, model, warm_tools)
from agents.live import run_turn
probe = run_turn(warm_graph, 'Calculate income for October 1–10, 2026.', 'warm-up')
print('Probe reply:', probe.answer)
print('Probe tools:', [name for _, name, _ in probe.calls])
assert any(name == 'financial_summary' for _, name, _ in probe.calls)
assert '4200' in probe.answer.replace(',', '')"""

WORKER = """# Test one specialist in isolation before evaluating the whole team.
from langchain.agents import create_agent

worker = create_agent(model, tools=[finance_tools(data)['financial_summary']],
                      system_prompt=RULES, name='ledger')
result = worker.invoke({'messages': [{'role': 'user', 'content':
                       'Use your tool to calculate income for October 1–10, 2026.'}]})
for message in result['messages']:
    print(message.type, message.text)
calls = [call['name'] for message in result['messages']
         for call in getattr(message, 'tool_calls', [])]
assert 'financial_summary' in calls, calls
assert '4200' in result['messages'][-1].text.replace(',', '')"""

EVALUATE = """records = evaluate(graph, set(tools))
metrics = summarize(records)
import json
print('VERIFIED_METRICS', json.dumps(metrics, sort_keys=True))
assert metrics['completed_turns'] == metrics['scenarios'], records
assert metrics['model_calls'] > 0 and metrics['finance_calls'] > 0, metrics
if architecture == 'single':
    assert metrics['handoffs'] == metrics['returns'] == 0
elif architecture == 'supervisor':
    assert metrics['handoffs'] and metrics['returns'], metrics
else:
    assert metrics['handoffs'] and not metrics['returns'], metrics
    assert any(row.get('start_agent') for row in records), records"""


def build(mode):
    folder, title, explanation = NOTEBOOKS[mode]
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [
        md(f"# SmartSpend | {title}\n\n{explanation}\n\n"
           "The same model configuration, synthetic ledger, finance functions and natural-language "
           "scenarios are shared by all three architectures."),
        md("## 1. Setup\n\nIn local Jupyter, install the pinned requirements and start Ollama "
           "or configure a supported provider. In Colab, authorize the `GROQ_API_KEY` notebook "
           "secret or configure a local inference endpoint."),
        code("architecture = " + repr(mode) + "\n" + SETUP),
    ]
    if mode == "supervisor":
        cells += [md("## 2. Test a worker first"), code(WORKER)]
    cells += [
        md("## " + ("3" if mode == "supervisor" else "2") + ". Build the agents and inspect the graph"),
        code(MAKE),
        md("## Evaluate the shared conversation\n\nThe untimed probe checks provider tool support. "
           "The timed suite sends only the latest message for each turn and uses a single thread "
           "to retain conversation state. Trace output includes actual model-selected tools and results."),
        code(WARM),
        code(EVALUATE),
        md("## Memory and routing\n\nThe same follow-up in a fresh conversation has neither "
           "the previous messages nor the saved savings plan. The swarm also checks that the next "
           "turn starts with the persisted specialist."),
        code("demonstrate_memory(architecture, model, data, graph)"),
    ]
    for index, cell in enumerate(cells):
        cell.id = f"{mode}-{index:02d}"
    return folder, nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=NOTEBOOKS)
    parser.add_argument("--draft", action="store_true", help="Write source cells without executing.")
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
        for mode in ([args.only] if args.only else NOTEBOOKS):
            folder, notebook = build(mode)
            path = ROOT / folder / "SmartSpend.ipynb"
            path.parent.mkdir(exist_ok=True)
            if not args.draft:
                print(f"Executing {path.relative_to(ROOT)}", flush=True)
                km = AsyncKernelManager(kernel_name="smartspend", kernel_spec_manager=manager)
                NotebookClient(notebook, km=km, timeout=3600,
                               resources={"metadata": {"path": str(path.parent)}}).execute()
                assert all(cell.execution_count is not None and cell.outputs
                           for cell in notebook.cells if cell.cell_type == "code")
            nbf.validate(notebook)
            nbf.write(notebook, path)


if __name__ == "__main__":
    main()
