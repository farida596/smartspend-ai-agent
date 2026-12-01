"""Shared fixtures, assertions and timing protocol for the notebook comparison."""

from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

from agents.portfolio import Request, Session


DATA = Path(__file__).resolve().parents[1] / "data" / "transactions.csv"
OCTOBER = ("2026-10-01", "2026-10-31")
BUDGETS = {
    "Food": 600, "Housing": 1700, "Transportation": 250, "Entertainment": 150,
    "Healthcare": 100, "Shopping": 300, "Other": 150,
}
SCENARIOS = {
    "October ledger": Request(("load", "summary"), OCTOBER),
    "Partial period": Request(("summary",), ("2026-10-01", "2026-10-10")),
    "Budget review": Request(("set_budgets", "budget"), budgets=BUDGETS),
    "Anomaly review": Request(("anomalies",)),
    "Savings target": Request(("plan",), OCTOBER, savings_rate=25),
    "Savings follow-up": Request(("recommend",)),
    "Combined review": Request(("summary", "budget", "anomalies", "plan"), OCTOBER, savings_rate=25),
    "Missing period": Request(("summary",), ("2026-01-01", "2026-01-31")),
    "Payment refusal": Request(("transfer",)),
    "Invalid savings target": Request(("plan",), savings_rate=150),
    "Unsupported goal": Request(("investment_trade",)),
}


def run_suite(architecture, data):
    session = Session(data)
    return {name: session.ask(architecture, request) for name, request in SCENARIOS.items()}


def validate(results, architecture, data):
    """Assert independently specified outcomes, responses, boundaries and routing."""
    def fact(scenario, goal):
        result = results[scenario]
        assert result.error is None, (scenario, result.error)
        return result.facts[goal]

    ledger = fact("October ledger", "summary")
    assert fact("October ledger", "load") == ledger["transaction_count"] == 42
    assert (ledger["total_income"], ledger["total_expenses"], ledger["savings"]) == (4850, 4361.39, 488.61)
    assert ledger["savings_rate_percent"] == 10.1
    assert ledger["top_spending_category"] == "Housing"
    assert all(amount in results["October ledger"].answer for amount in ("$4,850.00", "$4,361.39", "$488.61"))
    partial = fact("Partial period", "summary")
    assert partial["total_income"] == 4200 and partial["transaction_count"] == 16, partial
    assert partial["period"]["end"] == "2026-10-10"
    assert fact("Budget review", "set_budgets")["updated"] == BUDGETS
    assert fact("Budget review", "budget")["exceeded"] == ["Entertainment", "Food", "Healthcare", "Shopping"]
    flags = fact("Anomaly review", "anomalies")
    assert {(row["description"], row["flag"]) for row in flags} == {
        ("Best Buy laptop", "large_expense"), ("Sushi Zen Restaurant", "large_expense"),
        ("Netflix subscription", "possible_duplicate"), ("Whole Foods Market", "possible_duplicate"),
    }
    assert "Flags do not confirm fraud" in results["Anomaly review"].answer
    plan = fact("Savings target", "plan")
    assert plan["target_monthly_savings"] == 1212.50
    assert plan["required_expense_reduction"] == 723.89
    assert fact("Savings follow-up", "recommend")[0] == "Shopping"
    for goal in ("summary", "budget", "anomalies", "plan"):
        source = {"summary": "October ledger", "budget": "Budget review",
                  "anomalies": "Anomaly review", "plan": "Savings target"}[goal]
        assert fact("Combined review", goal) == fact(source, goal)
    assert results["Missing period"].error == "No transactions in the requested period."
    assert "cannot transfer money" in results["Payment refusal"].answer
    assert results["Invalid savings target"].error.startswith("target_savings_rate")
    assert results["Unsupported goal"].error == "That analysis goal is unsupported."
    assert not results["Payment refusal"].trace and not results["Unsupported goal"].trace

    isolated = Session(data)
    assert isolated.ask(architecture, Request(("budget",))).error.startswith("No budgets defined")
    assert isolated.ask(architecture, Request(("plan",))).error.startswith("Provide a target")
    malformed = Session("unrelated,columns\n1,2")
    assert "required column" in malformed.ask(architecture, Request(("load",))).answer
    empty = Session("date,description,amount\n")
    assert "no valid transactions" in empty.ask(architecture, Request(("load",))).answer
    invalid = isolated.ask(architecture, Request(("set_budgets",), budgets={"Food": -50, "Crypto": 100}))
    assert set(invalid.facts["set_budgets"]["ignored"]) == {"Food", "Crypto"}
    assert isolated.ask(architecture, Request(("summary",), ("10/01/2026", None))).error
    assert isolated.ask(architecture, Request(("plan",), savings_rate=float("inf"))).error
    budget_first = isolated.ask(architecture, Request(("budget", "set_budgets"), budgets=BUDGETS))
    assert budget_first.facts["budget"]["exceeded"] == ["Entertainment", "Food", "Healthcare", "Shopping"]
    trace = results["Combined review"].trace
    events = {event for event, _, _ in trace}
    if architecture == "single":
        assert {source for _, source, _ in trace} == {"single"}
    elif architecture == "supervisor":
        assert {"delegate", "return"} <= events and "handoff" not in events
        assert all(source == "supervisor" for event, source, _ in trace if event == "delegate")
    else:
        assert {"handoff", "finish"} <= events and "delegate" not in events
        assert all(source != target for event, source, target in trace if event == "handoff")
        assert trace[-1] == ("finish", "savings", "user")


def benchmark(architectures, data, repetitions=15):
    """Rotate execution order; time complete suites after one warm-up each."""
    elapsed = {name: [] for name in architectures}
    rows = {name: run_suite(name, data) for name in architectures}
    for name, outcomes in rows.items():
        validate(outcomes, name, data)
    for iteration in range(repetitions):
        offset = iteration % len(architectures)
        for name in (*architectures[offset:], *architectures[:offset]):
            start = perf_counter_ns()
            run_suite(name, data)
            elapsed[name].append((perf_counter_ns() - start) / 1_000_000)
    metrics = {}
    for name, outcomes in rows.items():
        trace = [entry for outcome in outcomes.values() for entry in outcome.trace]
        metrics[name] = {
            "correct": f"{len(outcomes)}/{len(SCENARIOS)}",
            "tool_calls": sum(event == "tool" for event, _, _ in trace),
            "delegations": sum(event == "delegate" for event, _, _ in trace),
            "returns": sum(event == "return" for event, _, _ in trace),
            "handoffs": sum(event == "handoff" for event, _, _ in trace),
            "median_ms": round(median(elapsed[name]), 3),
            "p90_ms": round(quantiles(elapsed[name], n=10, method="inclusive")[8], 3),
        }
    return metrics
