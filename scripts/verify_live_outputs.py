"""Verify checked-in live notebook results and synchronize the README comparison."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import nbformat


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = (
    ("single_agent", "Single Agent"),
    ("supervisor", "Supervisor"),
    ("swarm", "Swarm"),
)


def inspect(root):
    dataset = hashlib.sha256((root / "data/transactions.csv").read_text(encoding="utf-8").encode()).hexdigest()
    evidence = []
    for folder, label in NOTEBOOKS:
        notebook = nbformat.read(root / folder / "SmartSpend.ipynb", as_version=4)
        nbformat.validate(notebook)
        cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        assert [cell.execution_count for cell in cells] == list(range(1, len(cells) + 1)), folder
        assert all(cell.outputs for cell in cells), folder
        outputs = [output for cell in cells for output in cell.outputs]
        assert not any(output.output_type == "error" for output in outputs), folder
        text = "".join(output.get("text", "") for output in outputs)
        assert dataset in text and "graph TD" in text and "Agent:" in text, folder
        assert "Fresh thread response:" in text, folder
        line = re.search(r"^VERIFIED_METRICS (\{.*\})$", text, re.MULTILINE)
        assert line is not None, folder
        stats = json.loads(line[1])
        assert stats["scenarios"] == stats["completed_turns"] == 11, (folder, stats)
        assert stats["model_calls"] > 0 and stats["finance_calls"] > 0, (folder, stats)
        if folder == "single_agent":
            assert stats["handoffs"] == stats["returns"] == 0, stats
        elif folder == "supervisor":
            assert stats["handoffs"] and stats["returns"], stats
        else:
            assert stats["handoffs"] and not stats["returns"], stats
            assert "Persisted active specialist:" in text and "Next turn entered:" in text
        model = re.search(r"^Model: (.+)$", text, re.MULTILINE)
        assert model, folder
        evidence.append((label, model[1], stats))
    assert len({model for _, model, _ in evidence}) == 1, evidence
    return evidence


def table(rows):
    yield f"Model used across these runs: `{rows[0][1]}`."
    yield ""
    yield "| Architecture | Correct | LLM calls | Finance calls | Transfers / returns | Full suite (s) | Median turn (s) |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    for label, _, row in rows:
        yield (f"| {label} | {row['passed']}/{row['scenarios']} | {row['model_calls']} | "
               f"{row['finance_calls']} | {row['handoffs']} / {row['returns']} | "
               f"{row['suite_seconds']:.3f} | {row['median_turn_seconds']:.3f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-readme", action="store_true")
    args = parser.parse_args()
    rendered = "\n".join(table(inspect(ROOT)))
    print(rendered)
    readme = ROOT / "README.md"
    content = readme.read_text(encoding="utf-8")
    start, end = "<!-- LIVE RESULTS START -->", "<!-- LIVE RESULTS END -->"
    before, remainder = content.split(start, 1)
    saved, after = remainder.split(end, 1)
    if args.update_readme:
        readme.write_text(f"{before}{start}\n{rendered}\n{end}{after}", encoding="utf-8")
    elif saved.strip() != rendered.strip():
        raise SystemExit("README results differ from the executed notebooks.")


if __name__ == "__main__":
    main()
