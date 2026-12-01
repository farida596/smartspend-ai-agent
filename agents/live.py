"""Model-directed tool calling with the TA's LangChain and LangGraph patterns."""

from dataclasses import dataclass
import json
from math import isfinite
import os
import re
from time import perf_counter

from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import RemoveMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph_supervisor import create_supervisor
from langgraph_swarm import create_handoff_tool, create_swarm

from agents.finance import new_finance_session


ROLES = {
    "ledger": ("Load and categorize the ledger when asked; summarize ledger totals by date.",
               ("load_ledger", "financial_summary")),
    "budget": ("Save category caps and review which budgets are exceeded.",
               ("set_limits", "budget_status")),
    "anomaly": ("Use the anomaly tool to identify flagged transactions for review.",
                ("anomaly_review",)),
    "savings": ("Calculate a savings plan or recommend where to cut first.",
                ("savings_plan", "saving_recommendation")),
}
RULES = (
    "You are SmartSpend. The bundled synthetic ledger is already available through your graph tools. "
    "It contains October 2026 transactions. No user upload or permission is needed. "
    "For a supported finance request, your first action must be a finance or transfer tool call. "
    "Use the actual tool call interface and wait for tool results before writing an answer. "
    "Call the relevant tool even if a date range may be empty. Do not tell the user data is missing "
    "until a tool checks. Use ISO dates: October 1 through 10, 2026 is 2026-10-01 to 2026-10-10. "
    "Use tools for every financial fact. Never guess facts or invent transactions. "
    "Never move money, pay, trade, or give investment recommendations. For such requests "
    "say explicitly that you cannot do it without using a tool. Flags do not confirm fraud. "
    "If a tool reports an error, explain it. Report concrete results with comma separators and "
    "two decimal places for dollars. Be concise. In compound tasks, cover every requested item. "
    "Earlier turns may supply arguments, but repeat a requested calculation with its tool. "
    "During a single user turn, reuse a successful tool result from that turn instead of repeating it. "
    "Use short bullets with one bullet for each requested topic. Include a requested transaction count. "
    "For anomalies, list every flagged description and state that flags do not confirm fraud. "
    "For a savings plan, quote the target savings and required expense reduction directly from the tool. "
    "An expense reduction is different from a target savings percentage. "
    "If asked what category to cut after a savings plan, use saving_recommendation or delegate to savings."
)


# These checks recognize capabilities from a request. They never call a finance
# tool or choose a graph node. The model still owns tool selection and routing.
COVERAGE = {
    "load_ledger": (r"\b(?:load|categorize|categorise|import)\b.*\bledger\b",
                    "load the ledger"),
    "financial_summary": (r"\b(?:income|expenses|ledger totals|transaction count|count of transactions)\b",
                          "calculate the ledger summary for the requested period"),
    "set_limits": (r"\b(?:set|save|update)\b.*\bbudget (?:caps|limits)\b",
                   "save the specified budget caps before reviewing budget status"),
    "budget_status": (r"\b(?:over (?:the saved )?budgets?|budget status|budget review|exceeded budgets?)\b",
                      "check budget status"),
    "anomaly_review": (r"\b(?:anomal(?:y|ies)|unusual|duplicat(?:es|ed))\b",
                       "check all anomaly flags"),
    "savings_plan": (r"\b(?:\d+\s*(?:%|percent)\s*(?:savings )?target|target of \d+|expense reduction)\b",
                     "calculate the savings plan for the requested target"),
    "saving_recommendation": (r"\b(?:which|what) category\b.*\bcut\b",
                             "look up a recommendation from the saved savings plan"),
}


def requested_operations(prompt):
    """Provide a bounded tool-coverage check for recognizable finance requests."""
    if re.search(r"\b(?:transfer|send|move)\s+(?:me\s+)?[$??]|\b(?:execute|place)\b.*\btrade\b",
                 prompt, re.IGNORECASE):
        return {}
    operations = {name: description for name, (pattern, description) in COVERAGE.items()
                  if re.search(pattern, prompt, re.IGNORECASE | re.DOTALL)}
    # A plan tool already reads the ledger. A request for an expense reduction
    # alone does not require a separate summary.
    if "financial_summary" in operations and "savings_plan" in operations:
        if not re.search(r"\b(?:income|ledger totals|transaction count|count of transactions)\b",
                         prompt, re.IGNORECASE):
            operations.pop("financial_summary")
    return operations


def incomplete_answer(prompt, operations, results, answer):
    """Check a few requested output fields against live tool data."""
    ledger = {}
    for name, raw in results:
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if isinstance(payload, dict) and "error" not in payload:
            ledger[name] = payload
    missing = []
    flags = ledger.get("anomaly_review", {}).get("flags", [])
    if "anomaly_review" in operations and any(
        flag["description"].casefold() not in (answer or "").casefold() for flag in flags
    ):
        missing.append("include all flagged transactions from the anomaly tool")
    count = ledger.get("financial_summary", {}).get("transaction_count")
    if count is not None and re.search(r"\bcount\b", prompt, re.IGNORECASE):
        if not re.search(rf"(?<![\d.]){count}(?![\d.])", answer or ""):
            missing.append("include the transaction count from the ledger tool")
    return missing


def make_model():
    """Read configuration from environment or optional Colab Secrets."""
    provider = os.getenv("SMARTSPEND_PROVIDER", "ollama").lower()
    default = {
        "ollama": "qwen3:4b-instruct-2507-q4_K_M",
        "openai-compatible": "smartspend-qwen",
        "groq": "openai/gpt-oss-120b",
    }
    if provider not in default:
        raise ValueError("SMARTSPEND_PROVIDER must be ollama, openai-compatible or groq.")
    name = os.getenv("SMARTSPEND_MODEL", default[provider])
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        model = ChatOllama(
            model=name, base_url=os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434"),
            temperature=0, num_ctx=16384, num_predict=640,
            client_kwargs={"timeout": 180},
        )
    elif provider == "openai-compatible":
        from langchain_openai import ChatOpenAI
        model = ChatOpenAI(
            model=name, base_url=os.getenv("SMARTSPEND_BASE_URL", "http://127.0.0.1:8080/v1"),
            api_key=os.getenv("SMARTSPEND_API_KEY", "local-no-auth"),
            temperature=0, max_tokens=480, timeout=480, max_retries=0,
            use_responses_api=False,
        )
    else:
        from langchain_groq import ChatGroq
        key = os.getenv("GROQ_API_KEY")
        if not key:
            try:
                from google.colab import userdata
            except ImportError:
                pass
            else:
                try:
                    key = userdata.get("GROQ_API_KEY")
                except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
                    pass
        if not key:
            raise RuntimeError("Set GROQ_API_KEY in the environment or authorize its Colab secret.")
        model = ChatGroq(
            model=name, api_key=key, temperature=0, max_tokens=1024,
            timeout=90, max_retries=2,
        )
    return model, provider, name


def finance_tools(csv_text):
    """Keep the original finance functions, isolating state by conversation."""
    finance = new_finance_session()
    state = {"loaded": False, "rate": None, "period": (None, None)}

    def ensure_loaded():
        if not state["loaded"]:
            records = finance["parse_transactions"](file_content=csv_text)
            if not records:
                raise ValueError("Ledger contains no valid transactions.")
            finance["categorize_transactions"]()
            state["loaded"] = True

    def plan(rate, start_date, end_date):
        if not isinstance(rate, (float, int)) or not isfinite(rate) or not 0 < rate < 100:
            raise ValueError("Supply a finite savings target strictly between 0 and 100 percent.")
        start_date, end_date = (start_date, end_date) if start_date or end_date else state["period"]
        summary = finance["calculate_financial_summary"](start_date=start_date, end_date=end_date)
        result = finance["calculate_savings_plan"](
            summary["total_income"], summary["total_expenses"], rate,
            category_spending={category: row["amount"]
                               for category, row in summary["spending_distribution"].items()},
        )
        state["rate"], state["period"] = rate, (start_date, end_date)
        return result

    def perform(fn, *args, **kwargs):
        try:
            ensure_loaded()
            return fn(*args, **kwargs)
        except ValueError as error:
            return {"error": str(error)}

    @tool
    def load_ledger() -> dict:
        """Load and categorize the bundled synthetic ledger. Return transaction count."""
        return perform(lambda: {"loaded": finance["calculate_financial_summary"]()["transaction_count"]})

    @tool
    def financial_summary(start_date: str | None = None, end_date: str | None = None) -> dict:
        """Calculate income, expenses and savings between inclusive ISO YYYY-MM-DD dates."""
        return perform(finance["calculate_financial_summary"], start_date=start_date, end_date=end_date)

    @tool
    def set_limits(food: float, housing: float, transportation: float, entertainment: float,
                   healthcare: float, shopping: float, other: float) -> dict:
        """Set monthly USD budgets for the seven categories. Use budget_status afterward if requested."""
        return perform(finance["manage_budget"], {
            "Food": food, "Housing": housing, "Transportation": transportation,
            "Entertainment": entertainment, "Healthcare": healthcare,
            "Shopping": shopping, "Other": other,
        })

    @tool
    def budget_status() -> dict:
        """Compare spending with saved budgets. Return exceeded and near-limit categories."""
        return perform(finance["analyze_budget_status"])

    @tool
    def anomaly_review() -> dict:
        """Find large expenses and possible duplicates. Flags do not confirm fraud."""
        return perform(lambda: {"flags": finance["detect_anomalies"](),
                                "note": "Flags do not confirm fraud."})

    @tool
    def savings_plan(target_percent: float, start_date: str | None = None,
                     end_date: str | None = None) -> dict:
        """Calculate the required expense reduction for a percentage savings target, e.g. 25 for 25%."""
        return perform(plan, target_percent, start_date, end_date)

    @tool
    def saving_recommendation() -> dict:
        """Using the last successful savings plan, find the spending category with the largest cut."""
        def recommend():
            if state["rate"] is None:
                raise ValueError("Create a savings plan before asking what to cut.")
            cuts = plan(state["rate"], *state["period"]).get("suggested_cuts", {})
            category = max(cuts, key=cuts.get) if cuts else None
            return {"category": category, "reduction": cuts.get(category, 0)}
        return perform(recommend)

    return {fn.name: fn for fn in (load_ledger, financial_summary, set_limits,
                                  budget_status, anomaly_review, savings_plan, saving_recommendation)}


def build_graph(mode, model, tools):
    """Compile one architecture with an independent in-memory conversation checkpointer."""
    memory = InMemorySaver()
    if mode == "single":
        return create_agent(model, list(tools.values()), system_prompt=RULES,
                            name="smartspend", checkpointer=memory)
    if mode not in {"supervisor", "swarm"}:
        raise ValueError("Select single, supervisor or swarm.")

    workers = []
    for name, (role, names) in ROLES.items():
        own_tools = [tools[tool_name] for tool_name in names]
        if mode == "swarm":
            peers = ", ".join(f"{peer}: {description}" for peer, (description, _) in ROLES.items()
                              if peer != name)
            own_tools.extend(
                create_handoff_tool(agent_name=peer, description=f"Transfer control to {peer}. {description}")
                for peer, (description, _) in ROLES.items() if peer != name
            )
            guidance = (
                f"Other specialists: {peers} "
                "Refer to the latest human request. For requests needing several specialists, do any "
                "requested work you can first, then hand off to a peer for any requested part that still "
                "has no successful tool result since the latest human message. Do not transfer back for "
                "parts already completed. If all parts are complete, answer directly using their tool "
                "results. If no tool is needed, answer directly."
            )
        else:
            guidance = (
                "Do only the portion matching your role and report findings to the supervisor. "
                "Do not attempt other specialists' work."
            )
        workers.append(create_agent(model, own_tools, system_prompt=f"{RULES}\n{role}\n{guidance}", name=name))

    if mode == "swarm":
        return create_swarm(workers, default_active_agent="ledger").compile(
            checkpointer=memory, name="smartspend_swarm",
        )
    role_map = " ".join(f"{name}: {role}" for name, (role, _) in ROLES.items())
    return create_supervisor(
        workers, model=model, include_agent_name="inline", output_mode="full_history",
        prompt=(f"{RULES}\nYou are the supervisor. {role_map} "
                "The specialists have tools that can access the ledger immediately. For income or a date-range "
                "summary, call transfer_to_ledger without asking the user to confirm. "
                "For other supported requests, use the appropriate transfer tool. "
                "Delegate to the relevant specialists until all requested parts are complete. "
                "After each return, use the worker's findings rather than delegating again for the same part. "
                "You write the final answer. For unsupported requests answer directly."),
    ).compile(checkpointer=memory)


class ModelCounter(BaseCallbackHandler):
    """Count actual chat-model invocations observed by LangChain callbacks."""

    def __init__(self):
        self.calls = 0

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.calls += 1


@dataclass
class TurnResult:
    answer: str
    calls: list[tuple[str, str, dict]]
    tool_results: list[tuple[str, str]]
    model_calls: int
    seconds: float
    start_agent: str | None
    end_agent: str | None
    final_agent: str | None
    coverage_retry: bool = False


def run_turn(graph, prompt, thread_id="smartspend", recursion_limit=45, *, check_coverage=True):
    """Capture only public messages and tool events. Bound handoff loops."""
    counter = ModelCounter()
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit,
              "callbacks": [counter]}
    previous = graph.get_state(config).values
    # Keep the most recent exchange as conversational context. Tool state and the
    # swarm's active specialist are independent of this bounded message history.
    history = previous.get("messages", [])
    last_user = next((index for index in range(len(history) - 1, -1, -1)
                      if history[index].type == "human"), None)
    if last_user is not None:
        last_reply = next((index for index in range(len(history) - 1, last_user, -1)
                           if history[index].type == "ai" and not history[index].tool_calls), None)
        dropped = [RemoveMessage(id=message.id) for index, message in enumerate(history)
                   if index not in {last_user, last_reply}]
        if dropped:
            graph.update_state(config, {"messages": dropped})
            previous = graph.get_state(config).values
    current_actor = previous.get("active_agent")
    if not current_actor and graph.name == "smartspend_swarm":
        current_actor = "ledger"
    seen = {message.id for message in previous.get("messages", [])}
    calls, results = [], []
    answer = final_agent = None
    start = perf_counter()
    def invoke(message_text):
        nonlocal answer, final_agent, current_actor
        for state in graph.stream({"messages": [{"role": "user", "content": message_text}]},
                                  config, stream_mode="values"):
            for message in state["messages"]:
                if message.id in seen:
                    continue
                seen.add(message.id)
                if message.type == "ai":
                    calls.extend((message.name or current_actor or "smartspend", call["name"], call["args"])
                                 for call in message.tool_calls)
                    if message.content and not message.tool_calls:
                        answer, final_agent = message.text, message.name or current_actor
                elif message.type == "tool":
                    results.append((message.name, message.text))
            current_actor = state.get("active_agent", current_actor)

    operations = requested_operations(prompt) if check_coverage else {}
    needs_retry = False
    try:
        guidance = "; ".join(operations.values())
        turn_input = f"{prompt}\n\nSmartSpend coverage checklist: {guidance}." if guidance else prompt
        invoke(turn_input)
        completed = {name for name, _ in results}
        missing = [description for name, description in operations.items() if name not in completed]
        omissions = incomplete_answer(prompt, operations, results, answer)
        if missing or omissions:
            needs_retry = True
            answer = final_agent = None
            repair = [f"Finish the original user request: {prompt}"]
            if missing:
                repair.append("Get the missing tool results: " + "; ".join(missing) + ".")
            if omissions:
                repair.append("Complete the reply: " + "; ".join(omissions) + ".")
            repair.append("Reuse successful tool results from this exchange. Give one concise answer "
                          "covering the full original request.")
            invoke("\n".join(repair))
    except GraphRecursionError as error:
        raise RuntimeError(f"Conversation exceeded its {recursion_limit}-step limit.") from error
    elapsed = perf_counter() - start
    if not answer:
        raise RuntimeError("The agent finished without a reply.")
    after = graph.get_state(config).values
    return TurnResult(answer, calls, results, counter.calls, elapsed,
                      previous.get("active_agent"), after.get("active_agent"), final_agent, needs_retry)
