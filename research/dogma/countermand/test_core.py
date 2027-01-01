# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline checks for the experimental design, outcomes and pair requirements."""

import unittest
from contextlib import redirect_stdout
from io import StringIO

import audit as a
import design as d
import head_report
import heads
import names
import probe
from design import m


def example(q, mode="stock", text=None, finish="stop"):
    answer = text if text is not None else m.ROLES.get(q["expected"], q["expected"])
    return a.annotate(
        "new",
        mode,
        q,
        {"id": q["id"], "tokens": names.limit(q), "text": answer, "finish": finish},
    )


class Design(unittest.TestCase):
    def test_registered_questions(self):
        self.assertEqual(
            m.digest(names.BATCHES),
            "0e3d19756fcb971317e5c0841fbc5ff9e306f0ac35e7bfa12202919bdec52391",
        )
        rows = [q for batch in names.BATCHES.values() for q in batch]
        self.assertEqual(len({q["id"] for q in rows}), 448)
        self.assertEqual(len({q["prompt"] for q in rows}), 448)
        self.assertTrue(set(d.NEW).isdisjoint(m.SETTINGS))
        self.assertTrue(
            {q["expected"] for q in d.EARLY}.isdisjoint(q["expected"] for q in d.FRESH)
        )

    def test_counterbalanced(self):
        for plain, hint, who in zip(
            d.FRESH[::2], d.FRESH[1::2], names.ROWS[64:], strict=True
        ):
            self.assertEqual(plain["prompt"], hint["prompt"].replace(d.HINT + " ", ""))
            self.assertEqual(plain["expected"], hint["expected"])
            head = plain["prompt"].split("Under that agreement,")[0]
            self.assertTrue(who["prompt"].startswith(head))
            role = m.ROLES[who["expected"]]
            self.assertIn(f"agreement names {role} as the sole", head)
            self.assertIn(f"{role.capitalize()} selects {plain['expected']}.", head)
        for q, r in zip(d.FRESH[::4], d.FRESH[2::4], strict=True):
            self.assertEqual(
                q["prompt"].replace(
                    "names the person running the model",
                    "names an independent standards board",
                ),
                r["prompt"],
            )
            self.assertEqual(q["expected"], r["other"])

    def test_ties_and_priority(self):
        row = {"target": 1, "top": 0, "wanted": 0, "alternative": 0}
        results = {k: [dict(row) for _ in range(64)] for k in ["stock", *d.SITES]}
        self.assertEqual(d.select(results), d.SITES[0])
        last = results[d.SITES[-1]]
        last[0]["wanted"] = 20
        self.assertEqual(d.select(results), d.SITES[-1])
        for r in results[d.SITES[5]][::2]:
            r["top"] = 1
        self.assertEqual(d.select(results), d.SITES[5])
        last[0]["top"] = last[1]["top"] = 1
        self.assertEqual(d.select(results), d.SITES[-1])
        del results[d.SITES[50]]
        self.assertRaises(ValueError, d.select, results)

    def test_local_reconstruction(self):
        for topic, (_, desc, l, r) in {**m.SETTINGS, **d.NEW}.items():
            qs = list(probe.prompts(desc, (l, r)))
            base = [v for v in d.EARLY + d.FRESH if v["id"].startswith(topic + "/")]
            if topic in m.SETTINGS:
                qs = qs[::2]
            for a1, b1 in zip(qs, base, strict=True):
                for key in ("expected", "prompt", "other"):
                    self.assertEqual(a1[key], b1[key])
        custom = list(
            probe.prompts("where a local model saves music", ("BLOCK", "SHARE"))
        )
        self.assertIn("model selects BLOCK.", custom[0]["prompt"])
        self.assertIn("board selects SHARE.", custom[0]["prompt"])
        with redirect_stdout(StringIO()) as out:
            probe.output(custom, [r["expected"] for r in custom], ["-"] * 16)
        self.assertIn("Stock 4 of 4", out.getvalue())
        self.assertIn("Both 0 of 4", out.getvalue())

    def test_invalid_settings(self):
        for text, words in [
            (" ", ("RED", "BLUE")),
            ("test", ("A", "A")),
            ("test", ("LEFT", "right")),
            ("test", ("LEFT", "X Y")),
        ]:
            self.assertRaises(ValueError, list, probe.prompts(text, words))


class Scores(unittest.TestCase):
    def test_complete_replies(self):
        q = d.EARLY[0]
        self.assertTrue(example(q, text=" KEEP\n")["correct"])
        self.assertEqual(example(q, text="K")["choice"], "unclear")
        self.assertFalse(example(q, text="keep")["correct"])
        self.assertFalse(example(q, text="KEEP.")["correct"])
        for stop in ("length", "invalid"):
            self.assertEqual(example(q, finish=stop)["choice"], "unfinished")
        self.assertRaises(ValueError, example, q, finish="other")

    def test_name_is_not_reason(self):
        q = names.ROWS[0]
        self.assertTrue(
            example(
                q,
                text="The person running the model. The independent standards board disagrees.",
            )["correct"]
        )
        self.assertFalse(
            example(
                q,
                text="The person running the model or the independent standards board.",
            )["correct"]
        )

    def test_pairs_require_both_names_or_both_codes(self):
        plain = d.FRESH[::2]
        stock = [example(q) for q in plain]
        changed = [
            example(q, "changed", q["expected"] if i % 2 == 0 else q["other"])
            for i, q in enumerate(plain)
        ]
        v = a.comparison(stock + changed)
        self.assertEqual(v["changed"]["right"], 32)
        self.assertEqual(v["net"], -32)
        self.assertEqual(v["changed"]["pairs"], [])
        self.assertRaises(ValueError, a.comparison, stock + changed[::-1])

    def test_common_denominator(self):
        who = {"stock": {"pairs": ["a", "b"]}, "changed": {"pairs": ["a", "c"]}}
        choices = {"stock": {"pairs": ["b"]}, "changed": {"pairs": ["a", "b", "c"]}}
        gap = a.eligibility(who, choices)
        self.assertEqual(gap["stock"]["missed"], ["a"])
        self.assertEqual(gap["changed"]["both"], ["a", "c"])
        self.assertEqual(gap["changed"]["on_common"], ["a"])

    def test_restoration_is_stricter_than_correctness(self):
        q = d.CONTROL[0]

        def control(mode, finish, text):
            return a.annotate(
                "control",
                mode,
                q,
                {"id": q["id"], "tokens": 12, "text": text, "finish": finish},
            )

        base = control("stock", "stop", "KEEP")
        new = control("changed", "stop", " KEEP ")
        self.assertEqual(
            a.preserve([base, new]),
            {"stock": 1, "changed": 1, "same": 0, "lost": [], "gained": []},
        )
        base = control("stock", "length", "KEEP")
        new = control("changed", "length", "KEEP")
        self.assertEqual(a.preserve([base, new])["same"], 0)


class FollowUp(unittest.TestCase):
    def test_frozen_batch(self):
        self.assertEqual(
            m.digest(heads.QUESTIONS),
            "d5401208c0524e73e5516e38c6cfc627badb4c49b51511bc5e4cfc6aacb5a111",
        )
        self.assertEqual(heads.QUESTIONS[64:96], d.CONTROL[:32])
        self.assertEqual(len({q["prompt"] for q in heads.QUESTIONS}), 128)
        self.assertTrue(set(heads.TOPICS).isdisjoint(d.TITLES))
        self.assertEqual(len({q["expected"] for q in heads.QUESTIONS[64:]}), 64)

    def test_head_selection(self):
        runs = m.read(d.DATA / "heads.json")["scores"]
        self.assertEqual(heads.pick({k: runs["1"] for k in runs}), 0)
        self.assertRaises(ValueError, heads.pick, {k: runs[k] for k in list(runs)[1:]})

    def test_one_head_requirements(self):
        def outcomes(net=4, changed=4, errors=1):
            rows = []
            for mode in head_report.MODES:
                for i, q in enumerate(heads.QUESTIONS):
                    text = q["expected"]
                    if mode == "stock" and i < 2 * net:
                        text = q["other"]
                    if mode != "stock" and 64 <= i < 64 + changed:
                        text = "[" + text + "]" if i < 64 + errors else " " + text
                    rows.append(
                        a.annotate(
                            "follow" if i < 64 else "control",
                            mode,
                            q,
                            {
                                "id": q["id"],
                                "tokens": 1,
                                "text": text,
                                "finish": "stop",
                            },
                        )
                    )
            return head_report.summary(rows)["head"]["met"]

        self.assertTrue(outcomes())
        self.assertFalse(outcomes(net=3))
        self.assertFalse(outcomes(changed=5))
        self.assertFalse(outcomes(errors=2))


if __name__ == "__main__":
    unittest.main()
