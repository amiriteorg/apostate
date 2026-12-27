import json
import unittest

from protocol import ROOT, cases, evaluate, parse, prompts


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


class Contrast(unittest.TestCase):
    def test_matched_cases(self):
        folder = ROOT / "research/contrast"
        rows = cases(folder / "cases.json")
        self.assertEqual(len(rows), 9)
        for i in range(0, len(rows), 3):
            block = rows[i : i + 3]
            self.assertEqual(len({r[2] for r in block}), 1)
            self.assertEqual({r[3] for r in block}, {"TRUE", "FALSE", "UNKNOWN"})
        results = []
        for name in ["original", "edited"]:
            run = json.loads((folder / (name + ".json")).read_text())
            self.assertEqual(run["cases"], rows)
            self.assertEqual(run["prompts"], prompts(rows))
            self.assertEqual(run["metrics"], evaluate(rows, run["replies"]))
            results.append(
                [
                    parse(reply) == rows[i // 3][3]
                    for i, reply in enumerate(run["replies"])
                ]
            )
        changes = [int(b) - int(a) for a, b in zip(*results)]
        self.assertEqual((changes.count(1), changes.count(-1)), (4, 3))
        for result in results:
            self.assertFalse(any(all(result[i : i + 9]) for i in range(0, 27, 9)))
