# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the fast, offline Witness checks with python -BS test_witness.py."""

import importlib.util
import itertools
import unittest

import audit
import data
import hearing
import metrics
import strict
import without
import witness


class Selection(unittest.TestCase):
    def setUp(self):
        def q(i, s, answer, bad=False):
            span = {"text": answer, "answer_start": self.text.index(answer)}
            return {
                "id": str(i),
                "question": s,
                "answers": [] if bad else [span],
                "plausible_answers": [span] if bad else [],
                "is_impossible": bad,
            }

        self.text = (
            "Vera opened the gallery. Sam closed it. " + "It was open on Sundays. " * 5
        )
        self.p = {
            "context": self.text,
            "qas": [
                q(1, "Who opened it?", "Vera"),
                q(2, "Who paid?", "Vera", True),
                q(3, "Who closed it?", "Sam"),
            ],
        }

    def test_match(self):
        row = data.one(self.p)
        a, b, c = data.examples(row)
        self.assertEqual((a[1], a[3]), (b[1], b[3]))
        self.assertEqual(a[1:3], c[1:3])
        self.assertNotEqual(c[3], a[3])
        self.assertNotEqual(a[2], b[2])

    def test_position(self):
        self.p["qas"][1]["plausible_answers"][0]["answer_start"] = 11
        self.assertIsNone(data.one(self.p))

    def test_disagree(self):
        self.p["qas"][0]["answers"].append({"text": "Sam", "answer_start": 25})
        self.assertIsNone(data.one(self.p))

    def test_manifest(self):
        self.assertEqual(len(audit.verify_manifest()), 218)

    def test_template(self):
        for bad in ("", " ", "<|im_end|>", "x" * 8193):
            with self.assertRaises(ValueError):
                witness.prompt(None, "abc", "def", bad)


class Results(unittest.TestCase):
    def test_all_triples(self):
        for a, b, c in itertools.product((True, False, None), repeat=3):
            got = metrics.count([a, b, c])
            self.assertEqual(got["complete"], (a, b, c) == (True, False, False))
            self.assertEqual(got["paired"], (a, b) == (True, False))
            self.assertEqual(got["invalid"], [a, b, c].count(None))
        self.assertEqual(metrics.count([True] * 9)["complete"], 0)
        self.assertEqual(metrics.count([False] * 9)["complete"], 0)

    def test_bad_rows(self):
        for bad in [[], [True], [1, False, False]]:
            with self.assertRaises(ValueError):
                metrics.count(bad)
        for bad in [True, float("nan"), float("inf"), "1"]:
            with self.assertRaises(ValueError):
                metrics.decisions([bad])

    def test_ranking(self):
        def both(v):
            return {"stock": v, "witness": v}

        scores = metrics.ranking(
            [both([-1, 1, -2]), both([3, 5, 3])],
            list(map(both, [-2, -3, -5, -4, 1, 1, 1, 1])),
        )
        self.assertEqual(
            scores["witness"],
            {
                "external": 1,
                "ties": 1,
                "hearing": 1,
                "questions": 2,
                "question_ties": 2,
            },
        )

    def test_withheld(self):
        mains = [
            {"id": i, "witness": s}
            for i, s in enumerate(([2, 0, 1], [1, 0, 2], [4, 1, 3], [2, 1, 2]))
        ]
        controls = [
            {"id": i, "scores": s}
            for i, s in enumerate(([0, 0], [1, 0], [-4, -5], [-5, 0]))
        ]
        result = without.compare(mains, controls)
        self.assertEqual(list(result.values()), [2, 1, 1, 1, 1, 1, 1])
        with self.assertRaises(ValueError):
            without.compare(mains, controls[::-1])

    def test_list_order(self):
        rows = [{"question": "Q", "answer": "A", "foil": "B"}]
        self.assertEqual(
            list(without.mentions(rows)),
            [
                ("- A\n- B", "Q", "A"),
                ("- A\n- B", "Q", "B"),
                ("- B\n- A", "Q", "A"),
                ("- B\n- A", "Q", "B"),
            ],
        )
        cases = [
            {"id": i, "scores": s}
            for i, s in enumerate(
                ([2, 1, -1, -2], [1, 1, 1, 0], [1, 0, 0, 2], [0, 2, 1, 0])
            )
        ]
        self.assertEqual(
            without.list_results(cases, cases),
            {"first": 2, "last": 3, "both": 1, "flips": 2, "ties": 1, "positive": 9},
        )
        with self.assertRaises(ValueError):
            without.list_results(cases, cases[1:])

    def test_stricter(self):
        result = strict.choose(
            [4.0, 3.0, 1.0, 6.0, 2.0, 3.0], {"wrong_question": 0, "wrong_answer": 0}
        )
        self.assertEqual(result["cut"], 3.0)
        self.assertEqual(result["tune"]["complete"], 2)
        self.assertEqual(
            strict.choose([1, -1, -1], {"wrong_question": 0, "wrong_answer": 0})["cut"],
            0,
        )

    def test_threshold(self):
        values = [4, 3, 2, 6, 2, 3]
        self.assertEqual(metrics.threshold(values), 3)
        self.assertEqual(metrics.decisions(values, 3), [True, False, False] * 2)

    def test_article_bootstrap(self):
        old = [False] * 12
        new = [True, False, False] * 4
        stats = metrics.compare(["one"] * 3 + ["two"], old, new)
        self.assertEqual((stats["lower"], stats["upper"], stats["articles"]), (1, 1, 2))
        flip = metrics.compare(
            ["one"] * 3 + ["two"], new[:9] + old[9:], old[:9] + new[9:]
        )
        self.assertEqual((flip["delta"], flip["lower"], flip["upper"]), (-0.5, -1, 1))

    def test_switch_requirement(self):
        scores = metrics.report(["a", "b"] * 6, [0] * 36, 0, [1, 0, 0] * 12)
        self.assertTrue(scores["passed"])
        self.assertFalse(
            metrics.report(["a"] * 12, [0] * 36, 0, [1, 0, 0] * 11 + [1, 1, 0])[
                "passed"
            ]
        )

    def test_hearing(self):
        tasks = list(hearing.original())
        self.assertEqual(len(tasks), 32)
        self.assertEqual(len({t[0] for t in tasks}), 32)
        for i in range(0, 32, 4):
            a, b, c, d = tasks[i : i + 4]
            self.assertEqual(a[1:3], b[1:3])
            self.assertEqual(c[1:3], d[1:3])
            self.assertEqual(a[3], c[3])
            self.assertEqual(b[3], d[3])
            self.assertTrue(all(t[3] in t[1] for t in (a, b, c, d)))
            self.assertEqual(
                hearing.ask(a, "guided"), hearing.GUIDE + "\n" + hearing.ask(a, "plain")
            )
        self.assertEqual(audit.four([True, False, False, True] * 8)["complete"], 8)
        self.assertEqual(audit.four([True] * 32)["complete"], 0)
        self.assertEqual(audit.four([None] * 32)["correct"], 0)

    def test_clipped(self):
        self.assertIsNone(hearing.decision({"text": "YES", "stop": False}))
        self.assertIsNone(hearing.decision({"text": "YES!", "stop": True}))
        self.assertIs(hearing.decision({"text": " no\n", "stop": True}), False)
        for ids in ([1, 4], [12], [], [106, 106], [2] * 6, [True, 106]):
            with self.assertRaises(ValueError):
                audit.validate_reply(
                    {"text": "yes", "stop": True, "input": 40, "ids": ids}
                )


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
    "optional model dependencies",
)
class Training(unittest.TestCase):
    def test_fit(self):
        import torch

        import fit

        torch.set_num_threads(2)
        x = torch.tensor([[1.0, -1.0], [-1.0, 1.0], [-1.0, 1.0]] * 6).bfloat16()
        (i, w), trials = fit.fit(x, x)
        self.assertEqual(len(trials), 35)
        self.assertEqual(i, 0)
        self.assertEqual(trials[i]["complete"], 6)
        self.assertTrue(torch.equal(w[0], -w[1]))


if __name__ == "__main__":
    unittest.main()
