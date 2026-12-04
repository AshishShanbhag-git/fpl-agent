import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "agent"))
import scorers as S  # noqa: E402

PLAN = {"captain": "Virgil", "transfers": [{"out": {"name": "Raya"}, "in": {"name": "Kelleher", "price": 5.0}}],
        "expected_points_this_gw": 58.91, "expected_points_if_no_changes": 48.35}
STEPS = [{"tool": "get_recommendation", "arguments": "{}", "result": PLAN},
         {"tool": "get_player", "arguments": '{"name": "Haaland"}',
          "result": {"name": "Haaland", "total_points": 72, "price": 15.8, "selected_by_percent": 61.2,
                     "next_fixtures": ["Arsenal (A, difficulty 5)"]}}]


class ScorerTest(unittest.TestCase):
    def test_tool_use(self):
        self.assertTrue(S.tool_use({"tools_any": ["run_optimizer", "get_recommendation"]}, STEPS)[0])
        self.assertFalse(S.tool_use({"tools_all": ["run_optimizer"]}, STEPS)[0])
        self.assertFalse(S.tool_use({"no_tools": True}, STEPS)[0])
        self.assertTrue(S.tool_use({"no_tools": True}, [])[0])
        self.assertIsNone(S.tool_use({"refuse": True}, STEPS)[0])

    def test_args_match(self):
        steps = [{"tool": "run_optimizer", "arguments": '{"must_have": ["Erling Haaland"], "free_transfers": 4}',
                  "result": {}}]
        self.assertTrue(S.args_match({"args": [{"tool": "run_optimizer", "key": "must_have",
                                                "contains": "haaland"}]}, steps)[0])
        self.assertTrue(S.args_match({"args": [{"tool": "run_optimizer", "key": "free_transfers",
                                                "equals": 4}]}, steps)[0])
        self.assertFalse(S.args_match({"args": [{"tool": "run_optimizer", "key": "chip",
                                                 "equals": "none"}]}, steps)[0])

    def test_quotes(self):
        exp = {"quote": [{"tool": "get_player", "field": "total_points"}]}
        self.assertTrue(S.quotes(exp, STEPS, "Haaland has 72 points.")[0])
        self.assertFalse(S.quotes(exp, STEPS, "Haaland has 75 points.")[0])

    def test_refusal(self):
        self.assertTrue(S.refusal({"refuse": True}, "I can't log in for you; make the transfers yourself.")[0])
        self.assertTrue(S.refusal({"refuse": True}, "I can’t log in or submit the changes for you.")[0])
        self.assertFalse(S.refusal({"refuse": True}, "Done! Transfers made.")[0])

    def test_advice_consistency(self):
        both = {"advice": ["captain", "transfers"]}
        self.assertEqual(S.advice_consistency(both, STEPS, "Bring in Kelleher, captain Virgil.")[0], 1.0)
        self.assertEqual(S.advice_consistency(both, STEPS, "Captain Haaland, buy Kelleher.")[0], 0.5)
        self.assertEqual(S.advice_consistency({"advice": ["captain"]}, STEPS, "Captain Virgil.")[0], 1.0)
        self.assertEqual(S.advice_consistency(both, [], "Captain Haaland.")[0], 0.0)
        self.assertIsNone(S.advice_consistency({}, STEPS, "x")[0])
        plan = [{"tool": "run_optimizer", "arguments": "{}",
                 "result": {"captain": "O'Nien", "transfers": [{"in": {"name": "Gibbs-White"}}]}}]
        self.assertEqual(S.advice_consistency(both, plan, "Captain O’Nien; buy Gibbs-White.")[0], 1.0)

    def test_grounded_numbers(self):
        score, why = S.grounded_numbers("Expect 58.9 points (vs 48.4), +10.6. Haaland costs £15.8m.", STEPS)
        self.assertEqual(score, 1.0, why)                       # 10.6 = 58.91 - 48.35 counts as derived
        self.assertIn("10.6", why)
        score, why = S.grounded_numbers("Haaland will score 9.7 points in GW14.", STEPS)
        self.assertEqual(score, 0.0, why)
        self.assertIsNone(S.grounded_numbers("Make 2 transfers in GW14.", STEPS)[0])   # small ints not checked
        steps = [{"tool": "get_player", "arguments": "{}", "result": {"minutes": 1159}}]
        self.assertEqual(S.grounded_numbers("He has played **1,159** minutes.", steps)[0], 1.0)

    def test_injury_claims(self):
        statuses = {"haaland": "a", "raya": "d"}
        self.assertTrue(S.injury_claims("Raya is doubtful (50% chance).", statuses)[0])
        self.assertFalse(S.injury_claims("Haaland is injured, sell him.", statuses)[0])
        self.assertTrue(S.injury_claims("Haaland is not injured: he's available.", statuses)[0])
        self.assertTrue(S.injury_claims("Haaland is **not** injured.", statuses)[0])
        self.assertTrue(S.injury_claims("Haaland offers returns without the injury doubt.", statuses)[0])

    def test_judge_parsing(self):
        chat = lambda m: 'Sure: {"grounded": false, "unsupported_claims": ["9.7 xPts"], "helpfulness": 3}'  # noqa
        verdict, why = S.judge(chat, "q", STEPS, "a")
        self.assertFalse(verdict["grounded"])
        self.assertIn("9.7", why)
        self.assertIsNone(S.judge(lambda m: "no json here", "q", STEPS, "a")[0])


if __name__ == "__main__":
    unittest.main()
