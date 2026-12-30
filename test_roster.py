# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import unittest
from collections import Counter
from itertools import product

import partial_or as part
import roster_report as report
import roster_study as study
from test_ask_or import fake


def reply(text):
    return {"text": text, "limited": False}


def perfect(cases):
    items = list(report.examples())
    return [
        [reply(item["expected"]) for item in items[i :: len(cases)]]
        for i in range(len(cases))
    ]


class Roster(unittest.TestCase):
    def setUp(self):
        self.cases = study.examples()

    def test_prompts(self):
        items = list(report.examples())
        self.assertEqual(len(items), 576)
        for k in ("id", "prompt"):
            self.assertEqual(len({x[k] for x in items}), 576)
        self.assertEqual(
            [x["prompt"] for x in items],
            [q for a in zip(*study.questions(self.cases), strict=True) for q in a],
        )
        self.assertEqual(
            Counter(x["expected"] for x in items if x["view"] == "direct"),
            {"YES": 120, "NO": 24, "UNKNOWN": 48},
        )
        for i, c in enumerate(self.cases):
            for j in range(8):
                r = study.record(c, j)
                entries = dict(r["entries"])
                for side, key in zip(part.SIDES, study.key(c, j), strict=True):
                    name, text = r[side]
                    self.assertEqual(
                        key,
                        "UNKNOWN"
                        if name not in entries
                        else "YES"
                        if entries[name] == text
                        else "NO",
                    )
                for bit in (1, 2, 4):
                    other = study.record(c, j ^ bit)
                    a, b = [part.roster(x)["record"].split() for x in [r, other]]
                    self.assertEqual(sum(x != y for x, y in zip(a, b, strict=True)), 1)
        for name, structured in [("sample", True), ("plain", False)]:
            records = [
                study.record(self.cases[i], j) for i in (0, 5, 10, 15) for j in range(8)
            ]
            self.assertEqual(
                [
                    json.loads(line)
                    for line in (study.HERE / (name + ".jsonl"))
                    .read_bytes()
                    .splitlines()
                ],
                records if structured else list(map(part.roster, records)),
            )

    def test_logic(self):
        for a, b in product([*part.WORDS, None], repeat=2):
            expected = (
                None
                if None in (a, b)
                else "YES"
                if "YES" in (a, b)
                else "UNKNOWN"
                if "UNKNOWN" in (a, b)
                else "NO"
            )
            self.assertEqual(part.combine(a, b), expected)
        for raw in [
            {**reply("YES"), "limited": True},
            {**reply("UNKNOWN"), "status": "error"},
            reply("No"),
            reply("UNKNOWN."),
        ]:
            self.assertIsNone(part.parse(raw))
        r = study.record(self.cases[0], 1)
        out = part.ask([r], fake(["NO"]), lookup=True)
        self.assertEqual(
            out["results"],
            [
                {
                    "left": "UNKNOWN",
                    "right": "NO",
                    "absent": ["left"],
                    "answer": "UNKNOWN",
                }
            ],
        )
        self.assertEqual(len(out["calls"]), 1)
        self.assertEqual(
            part.ask([r], fake(["YES"]), lookup=True)["results"][0]["answer"], "YES"
        )
        empty = part.ask([{**r, "entries": []}], fake([]), lookup=True)
        self.assertEqual(empty["calls"], [])
        self.assertEqual(empty["results"][0]["answer"], "UNKNOWN")
        for bad in [
            {**r, "left": "Amy"},
            {**r, "entries": [["Lee", "left."], ["LEE", "stayed."]]},
            {**r, "entries": None},
        ]:
            with self.assertRaises(ValueError):
                part.roster(bad)

    def test_gains_and_losses(self):
        rows = perfect(self.cases)
        s = report.summarize(self.cases, rows)
        for m in report.METHODS:
            self.assertEqual(len(s[m]["complete"]), 24)
            self.assertEqual(len(s[m]["settled"]), 48)
            self.assertEqual(s[m]["distractor"], [])
        self.assertEqual([v["calls"] for v in s["costs"].values()], [192, 384, 288])
        rows[0][1] = reply("NO")
        rows[0][11] = reply("YES")
        rows[0][0] = reply("UNKNOWN")
        rows[0][4] = reply("NO")
        rows[0][7] = reply("maybe")
        s = report.summarize(self.cases, rows)
        self.assertEqual(s["direct"]["unsupported"], ["1-2"])
        self.assertEqual(s["direct"]["missed"], ["1-1"])
        self.assertEqual(s["direct"]["wrong"], ["1-5"])
        self.assertEqual(s["direct"]["invalid"], ["1-8"])
        self.assertEqual(s["separate"]["unsupported"], ["1-4"])
        self.assertEqual(s["changes"]["roster"]["recovered"], ["1-4"])
        self.assertFalse(report.passes(s, "roster"))
        s["misses"] = []
        for cost in s["costs"].values():
            cost.update(input=cost["calls"], output=1)
        self.assertTrue(report.passes(s, "roster"))
        self.assertFalse(report.passes(s, "separate"))
        s["changes"]["roster"]["losses"] = ["1-2"]
        self.assertFalse(report.passes(s, "roster"))
