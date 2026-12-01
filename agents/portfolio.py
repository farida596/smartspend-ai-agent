"""Auditable, deterministic agents for the three-way SmartSpend comparison."""

from dataclasses import dataclass, field
from math import isfinite

from agents.finance import new_finance_session


DOMAINS = {
    "expense": ("load", "summary"),
    "budget": ("set_budgets", "budget"),
    "anomaly": ("anomalies",),
    "savings": ("plan", "recommend"),
}
OWNER = {goal: name for name, goals in DOMAINS.items() for goal in goals}
DEPENDENCIES = {
    "summary": ("load",),
    "budget": ("load",),
    "anomalies": ("load",),
    "plan": ("summary",),
    "recommend": ("plan",),
}
LABELS = {
    "single": ("Single Agent", 1),
    "supervisor": ("Supervisor Multi-Agent System", 5),
    "swarm": ("Swarm Multi-Agent System", 4),
}


@dataclass(frozen=True)
class Request:
    """Structured intent with optional arguments, suitable for a UI or model adapter."""

    goals: tuple[str, ...]
    period: tuple[str | None, str | None] = (None, None)
    budgets: dict[str, float] | None = None
    savings_rate: float | None = None


@dataclass
class Run:
    facts: dict = field(default_factory=dict)
    trace: list[tuple[str, str, str]] = field(default_factory=list)
    answer: str = ""
    error: str | None = None


@dataclass
class Turn:
    request: Request
    result: Run
    pending: list[str]

    def finish(self):
        self.result.answer = "\n".join(explain(goal, self.result.facts[goal]) for goal in self.request.goals)

    def ready(self, owns):
        return [
            goal for goal in self.pending
            if owns(goal) and all(dep in self.result.facts for dep in DEPENDENCIES.get(goal, ()))
        ]


class Session:
    """One ledger and budget store per conversation. Use one turn at a time."""

    def __init__(self, csv_text: str):
        self.csv_text = csv_text
        self.tools = new_finance_session()
        self.loaded_count = None
        self.last_rate = None

    def call(self, run, agent, name, **kwargs):
        run.trace.append(("tool", agent, name))
        return self.tools[name](**kwargs)

    def act(self, turn, agent, goal):
        run, request = turn.result, turn.request

        def call(name, **kwargs):
            return self.call(run, agent, name, **kwargs)

        if goal == "load":
            if self.loaded_count is None:
                records = call("parse_transactions", file_content=self.csv_text)
                if not records:
                    raise ValueError("The CSV contains no valid transactions.")
                call("categorize_transactions")
                self.loaded_count = len(records)
            value = self.loaded_count
        elif goal == "summary":
            start, end = request.period
            value = call("calculate_financial_summary", start_date=start, end_date=end)
        elif goal == "set_budgets":
            value = call("manage_budget", category_budgets=request.budgets)
        elif goal == "budget":
            value = call("analyze_budget_status")
        elif goal == "anomalies":
            value = call("detect_anomalies")
        elif goal == "plan":
            summary = run.facts["summary"]
            rate = request.savings_rate if request.savings_rate is not None else self.last_rate
            if rate is None:
                raise ValueError("Provide a target savings rate to build a plan.")
            value = call(
                "calculate_savings_plan", monthly_income=summary["total_income"],
                current_expenses=summary["total_expenses"], target_savings_rate=rate,
                category_spending={
                    category: row["amount"] for category, row in summary["spending_distribution"].items()
                },
            )
            self.last_rate = rate
        else:
            cuts = run.facts["plan"].get("suggested_cuts", {})
            value = max(cuts.items(), key=lambda cut: cut[1]) if cuts else None
        run.facts[goal] = value
        turn.pending.remove(goal)

    def ask(self, architecture: str, request: Request) -> Run:
        run = Run()
        try:
            if architecture not in LABELS:
                raise ValueError("Choose single, supervisor or swarm.")
            if not request.goals:
                raise ValueError("Choose at least one analysis goal.")
            if "transfer" in request.goals:
                raise ValueError("SmartSpend can analyze finances. It cannot transfer money or make payments.")
            if any(goal not in OWNER for goal in request.goals):
                raise ValueError("That analysis goal is unsupported.")
            if "set_budgets" in request.goals and not isinstance(request.budgets, dict):
                raise ValueError("Provide category limits before setting a budget.")
            if request.savings_rate is not None and (
                not isinstance(request.savings_rate, (int, float)) or not isfinite(request.savings_rate)
            ):
                raise ValueError("Provide a finite numeric savings rate.")
            pending = []

            def include(goal):
                dependencies = DEPENDENCIES.get(goal, ())
                if goal == "budget" and "set_budgets" in request.goals:
                    dependencies += ("set_budgets",)
                for dependency in dependencies:
                    include(dependency)
                if goal not in pending:
                    pending.append(goal)

            for goal in request.goals:
                include(goal)
            turn = Turn(request, run, pending)
            if architecture == "single":
                self.single(turn)
            elif architecture == "supervisor":
                self.supervise(turn)
            else:
                first_goal = turn.ready(lambda goal: True)[0]
                peers = {name: Peer(name, self) for name in DOMAINS}
                peers[OWNER[first_goal]].receive(turn, peers)
        except ValueError as error:
            run.error = str(error)
            run.answer = run.error
        return run

    def single(self, turn):
        while turn.pending:
            goal = turn.ready(lambda goal: True)[0]
            turn.result.trace.append(("decide", "single", goal))
            self.act(turn, "single", goal)
        turn.finish()

    def supervise(self, turn):
        while turn.pending:
            goal = turn.ready(lambda goal: True)[0]
            worker = OWNER[goal]
            turn.result.trace.append(("delegate", "supervisor", worker))
            specialist_work(self, turn, worker)
            turn.result.trace.append(("return", worker, "supervisor"))
        turn.finish()


def specialist_work(session, turn, name):
    """A worker can act only on its assigned goals."""
    while ready := turn.ready(lambda goal: OWNER[goal] == name):
        goal = ready[0]
        turn.result.trace.append(("decide", name, goal))
        session.act(turn, name, goal)


@dataclass(frozen=True)
class Peer:
    name: str
    session: Session

    def receive(self, turn, peers, hops=0):
        """Work locally, then choose and call a ready peer without a supervisor."""
        if hops >= len(OWNER):
            raise RuntimeError("Swarm exceeded its progress bound.")
        specialist_work(self.session, turn, self.name)
        if turn.pending:
            ready = turn.ready(lambda goal: OWNER[goal] != self.name)
            if not ready:
                raise RuntimeError("No swarm peer can advance the request.")
            recipient = OWNER[ready[0]]
            turn.result.trace.append(("handoff", self.name, recipient))
            return peers[recipient].receive(turn, peers, hops + 1)
        turn.finish()
        turn.result.trace.append(("finish", self.name, "user"))


def explain(goal, value):
    money = lambda amount: f"${amount:,.2f}"
    if goal == "load":
        return f"Loaded and categorized {value} transactions."
    if goal == "summary":
        return (
            f"Income {money(value['total_income'])}; expenses {money(value['total_expenses'])}; "
            f"savings {money(value['savings'])} ({value['savings_rate_percent']}%). "
            f"Largest spending category: {value['top_spending_category'] or 'none'}."
        )
    if goal == "set_budgets":
        ignored = ", ".join(f"{key} ({reason})" for key, reason in value["ignored"].items())
        return f"Updated {len(value['updated'])} budget limits." + (f" Ignored: {ignored}." if ignored else "")
    if goal == "budget":
        return "Over budget: " + (", ".join(value["exceeded"]) or "none") + "."
    if goal == "anomalies":
        flags = "; ".join(f"{row['description']} ({row['flag']})" for row in value)
        return f"{len(value)} flags for review: {flags or 'none'}. Flags do not confirm fraud."
    if goal == "plan":
        return (
            f"At a {value['target_savings_rate_percent']:g}% target, save "
            f"{money(value['target_monthly_savings'])} monthly. "
            f"Required expense reduction: {money(value['required_expense_reduction'])}."
        )
    if value:
        return f"Start with {value[0]}, which has the largest suggested cut ({money(value[1])})."
    return "There is no discretionary cut to recommend for this plan."
