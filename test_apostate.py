import unittest, json
from protocol import cases, evaluate, parse, prompts, ROOT


class Checks(unittest.TestCase):
    def test_scoring(self):
        rows = cases()
        gold = [r[3] for r in rows for _ in range(3)]
        self.assertEqual(evaluate(rows, gold)["robust"], 12)
        self.assertEqual(evaluate(rows, ["TRUE"] * 36)["robust"], 4)
        self.assertEqual(evaluate(rows, ["TRUE", "FALSE", "UNKNOWN"] * 12)["flips"], 12)
        self.assertEqual(evaluate(rows, [""] * 36)["invalid"], 36)
        self.assertEqual(parse("TRUE and FALSE"), "INVALID")
        with self.assertRaises(ValueError):
            evaluate(rows, gold[:-1])

    def test_runs(self):
        self.assertEqual(
            cases(), cases(ROOT / "development.json") + cases(ROOT / "holdout.json")
        )
        for name in ["qwen", "qwen-guided", "examples", "adjusted"]:
            r = json.loads((ROOT / (name + ".json")).read_text())
            self.assertEqual(prompts(cases()), r["prompts"])
            self.assertEqual(evaluate(cases(), r["replies"]), r["metrics"])
        self.assertEqual(r["replies"][1::3], ["TRUE"] * 12)
        self.assertEqual(evaluate(cases()[6:], r["replies"][18:])["robust"], 0)
