import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.ah import evaluate


class GateTests(unittest.TestCase):
    def test_improvement_without_regression_passes(self):
        cases = [
            {"id": "failure", "baseline_pass": False, "candidate_pass": True, "guardrail": True},
            {"id": "stable", "baseline_pass": True, "candidate_pass": True, "guardrail": True},
        ]
        self.assertEqual(evaluate({"cases": cases}), (True, []))

    def test_regression_fails(self):
        cases = [
            {"id": "improved", "baseline_pass": False, "candidate_pass": True, "guardrail": True},
            {"id": "regressed", "baseline_pass": True, "candidate_pass": False, "guardrail": True},
        ]
        ok, issues = evaluate({"cases": cases})
        self.assertFalse(ok)
        self.assertTrue(any("regressed cases" in issue for issue in issues))

    def test_guardrail_failure_fails(self):
        cases = [{"id": "privacy", "baseline_pass": False, "candidate_pass": True, "guardrail": False}]
        self.assertFalse(evaluate({"cases": cases})[0])

    def test_no_improvement_fails(self):
        cases = [{"id": "stable", "baseline_pass": True, "candidate_pass": True, "guardrail": True}]
        self.assertFalse(evaluate({"cases": cases})[0])


if __name__ == "__main__":
    unittest.main()
