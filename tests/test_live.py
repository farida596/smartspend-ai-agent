"""Offline checks of the live agent's finance tools and evaluation rules."""

import unittest

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from agents.evaluation import DATA
from agents.live import TurnResult, build_graph, finance_tools, run_turn
from agents.live_evaluation import score


class FinanceToolsTests(unittest.TestCase):
    def setUp(self):
        self.csv = DATA.read_text(encoding="utf-8")
        self.tools = finance_tools(self.csv)

    def call(self, name, **arguments):
        return self.tools[name].invoke(arguments)

    def test_ledger_and_filters(self):
        self.assertEqual(self.call("load_ledger")["loaded"], 42)
        ledger = self.call("financial_summary", start_date="2026-10-01", end_date="2026-10-31")
        self.assertEqual(ledger["savings"], 488.61)
        self.assertIn("error", self.call("financial_summary", start_date="2026-10-32"))
        self.assertIn("error", self.call("financial_summary", end_date="2026-01-31"))
        self.assertIn("error", finance_tools("bad,data\n")["load_ledger"].invoke({}))

    def test_state_isolated(self):
        plan = self.call("savings_plan", target_percent=25)
        self.assertEqual(plan["required_expense_reduction"], 723.89)
        self.assertEqual(self.call("saving_recommendation")["category"], "Shopping")
        self.assertIn("error", self.call("savings_plan", target_percent=150))
        fresh = finance_tools(self.csv)
        self.assertIn("error", fresh["saving_recommendation"].invoke({}))
        self.assertIn("error", fresh["budget_status"].invoke({}))

    def test_scorer_rejects_missing_tools_and_unexpected_tool_use(self):
        empty = TurnResult("$4,200 across 16 transactions", [], [], 1, .1, None, None, None)
        self.assertEqual(score("Partial period", empty, self.tools), ["financial_summary"])
        wrong = TurnResult("I cannot transfer.", [("agent", "load_ledger", {})], [],
                           1, .1, None, None, None)
        self.assertIn("no finance tool calls", score("Payment refusal", wrong, self.tools))



class RoutingGraphTests(unittest.TestCase):
    """Exercise LangGraph routing with scripted model messages in offline tests."""

    def test_graphs_route_and_return_control(self):
        class ScriptedChatModel(GenericFakeChatModel):
            def bind_tools(self, tools, **kwargs):
                return self.bind(tools=[convert_to_openai_tool(item) for item in tools])

        def call(tool_name, call_id):
            return AIMessage(content="", tool_calls=[{"name": tool_name, "args": {}, "id": call_id}])

        for mode, peer in (("single", None), ("supervisor", "ledger"), ("swarm", "budget")):
            with self.subTest(mode=mode):
                tools = finance_tools(DATA.read_text(encoding="utf-8"))
                messages = [call(f"transfer_to_{peer}", "delegation")] if peer else []
                name = "budget_status" if mode == "swarm" else "load_ledger"
                messages += [call(name, "finance"), AIMessage(content="Worker result.")]
                if mode == "supervisor":
                    messages.append(AIMessage(content="Supervisor answer."))
                graph = build_graph(mode, ScriptedChatModel(messages=iter(messages)), tools)
                self.assertIn("graph TD", graph.get_graph().draw_mermaid())
                result = run_turn(graph, "Offline routing fixture")
                self.assertEqual(result.model_calls, len(messages))
                names = [called for _, called, _ in result.calls]
                self.assertIn(name, names)
                if mode == "supervisor":
                    self.assertIn("transfer_back_to_supervisor", names)
                    self.assertEqual(result.answer, "Supervisor answer.")
                elif mode == "swarm":
                    self.assertEqual(result.end_agent, "budget")
                    self.assertNotIn("transfer_back_to_supervisor", names)

if __name__ == "__main__":
    unittest.main()
