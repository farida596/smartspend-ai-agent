"""Regression checks for the three notebook implementations."""

import unittest

from agents.evaluation import DATA, run_suite, validate
from agents.portfolio import LABELS, Request, Session


class PortfolioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = DATA.read_text(encoding="utf-8")

    def test_shared_scenarios(self):
        for architecture in LABELS:
            with self.subTest(architecture=architecture):
                validate(run_suite(architecture, self.data), architecture, self.data)

    def test_identical_facts_replies_and_tool_counts(self):
        def observed(architecture):
            return {
                key: (run.facts, run.answer, run.error,
                      sum(kind == "tool" for kind, _, _ in run.trace))
                for key, run in run_suite(architecture, self.data).items()
            }

        for architecture in ("supervisor", "swarm"):
            with self.subTest(architecture=architecture):
                self.assertEqual(observed("single"), observed(architecture))

    def test_swarm_entry_and_handoff_are_request_dependent(self):
        for goals, entry, handoff in (
            (("set_budgets", "summary"), "budget", ("handoff", "budget", "expense")),
            (("anomalies", "plan"), "expense", ("handoff", "anomaly", "savings")),
        ):
            with self.subTest(goals=goals):
                outcome = Session(self.data).ask(
                    "swarm", Request(goals, budgets={"Food": 600}, savings_rate=25),
                )
                self.assertIsNone(outcome.error)
                self.assertEqual(outcome.trace[0][1], entry)
                self.assertIn(handoff, outcome.trace)


if __name__ == "__main__":
    unittest.main()
