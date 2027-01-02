# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild the registered tests and check the endpoints of every decision."""

import re
import unittest
from collections import Counter

import budget as b
import equations
from lectio import ex, read


class Design(unittest.TestCase):
    def test_replication(self):
        requests = equations.questions()
        self.assertIn(ex.sha(ex.encode(requests)).encode(), read("EQUATIONS.md"))
        facts = lambda qs: {q["prompt"].splitlines()[0] for q in qs}
        self.assertEqual(len(facts(requests)), 20)
        self.assertFalse(facts(requests) & facts(b.panel()))
        for q in requests:
            a, x, y, z = re.findall(r"\d+", q["prompt"])
            total = q["expected"]
            formula = f"{a} - {x} + {y} - {z} = {total}"
            steps = q["mode"] == "steps"
            reply = formula + ("\n\n" + total if steps else "")
            self.assertTrue(equations.faithful(q, {"text": reply, "finish": "stop"}))
            self.assertFalse(equations.faithful(q, {"text": reply, "finish": "length"}))
            for bad in (
                total,
                "0" + reply,
                "Answer " + reply,
                reply + "\n00",
                reply.replace("+", "-"),
                reply + "0",
            ):
                self.assertFalse(equations.faithful(q, {"text": bad, "finish": "stop"}))
            self.assertEqual(
                b.grade(q, {"text": reply, "finish": "stop"}),
                "right" if steps else "format",
            )

    def test_freeze(self):
        plan = read("BUDGET.md")
        for data in (ex.encode(b.panel()), read("muse.jsonl")):
            self.assertIn(ex.sha(data).encode(), plan)
        old = [q for q in ex.lines(read("muse.jsonl")) if q["reading"] == "whole"]
        new = [q for q in b.panel() if b.reused(q)]
        self.assertEqual(len(new), 20)
        for o, n in zip(old, new, strict=True):
            self.assertEqual(o["id"] + "/short", n["id"])
            for key in ("expected", "prompt", "prompt_sha"):
                self.assertEqual(o[key], n[key])

    def test_tasks(self):
        for seed in (101, 102, 1701):
            qs = b.panel(seed)
            self.assertEqual(120, len({q["id"] for q in qs}))
            for s, l, w in zip(qs[:40], qs[40:80], qs[80:], strict=True):
                self.assertEqual(s["prompt"], l["prompt"])
                self.assertEqual(s["prompt"].replace(b.DIRECT, b.STEPS), w["prompt"])
                self.assertEqual([q["limit"] for q in (s, l, w)], [8, 64, 64])
                self.assertEqual(len({q["expected"] for q in (s, l, w)}), 1)
            people, rooms = Counter(), Counter()
            for i, q in enumerate(qs[20:40]):
                first, second, query, _ = q["prompt"].splitlines()
                schedule = dict(re.findall(r"(\w+) takes (\w+)", first))
                places = dict(re.findall(r"(\w+) in room (\d\d)", second))
                who = query.split()[3]
                which = schedule[who]
                self.assertEqual(places[which], q["expected"])
                self.assertEqual(len(set(places.values())), 4)
                people[list(schedule).index(who)] += 1
                rooms[list(places).index(which)] += 1
                if i % 2:
                    self.assertNotEqual(q["expected"], qs[19 + i]["expected"])
                    self.assertEqual(
                        [first, second], qs[19 + i]["prompt"].splitlines()[:2]
                    )
            self.assertEqual(people, rooms)
            self.assertEqual(rooms, dict.fromkeys(range(4), 5))

    def test_grade(self):
        for text, expected in (
            (" 42 ", "right"),
            ("3 + 39\n42\n", "right"),
            ("24", "wrong"),
            ("=42", "format"),
            ("４２", "format"),
            ("", "format"),
            ("42\nfin", "format"),
        ):
            for finish in ("length", "stop"):
                self.assertEqual(
                    b.grade({"expected": "42"}, {"text": text, "finish": finish}),
                    expected if finish == "stop" else "cut",
                )

    def test_thresholds(self):
        scores = {
            task: {
                mode: {
                    "fixed": 1,
                    "lost": 1,
                    **{arm: {"right": n} for arm in ("muse", "iconoclast")},
                }
                for mode, n in zip(b.MODES, (0, 2, 6), strict=True)
            }
            for task in b.TASKS
        }
        self.assertEqual(list(b.verdicts(scores).values()), [True] * 3)
        scores["balance"]["long"]["iconoclast"]["right"] += 1
        scores["room"]["steps"]["lost"] += 1
        self.assertEqual(list(b.verdicts(scores).values()), [False] * 3)


if __name__ == "__main__":
    unittest.main()
