# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the wording experiment using independently reconstructed finish orders."""

import itertools
import json
import re
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path

import collect_pairs
import pairs_study
import position
import retention
import run_lectio as cli
import wording_reader
from lectio import ex, read

import pairs
import wording as w


def solve(prompt):
    facts = re.findall(r"(\d+) (beat|lost to) (\d+)\.", prompt)
    edges = [(x, y) if verb == "beat" else (y, x) for x, verb, y in facts]
    nodes = set(itertools.chain(*edges))
    (order,) = [
        v
        for v in itertools.permutations(nodes)
        if all(v.index(a) < v.index(b) for a, b in edges)
    ]
    return order, facts


def perfect(seed=w.SEED):
    return [
        {**q, "trial": {"finish": "stop", "text": q["expected"]}} for q in w.panel(seed)
    ]


def evidence():
    rows = w.panel()
    checks = {"build": pairs_study.RUNTIME, "weights": {}, "reverse": {}}
    for arm in w.ARMS:
        checks["weights"][arm] = pairs.WEIGHTS[arm]
        for q in rows:
            q[arm] = {
                "text": q["expected"],
                "finish": "stop",
                "input_sha": q["prompt_sha"],
                "tokens_sha": "a" * 64,
                "tokens": 3,
                "input": 190,
            }
        checks["reverse"][arm] = [raw(q, arm) for q in (rows[:8] + rows[-8:])[::-1]]
    return rows, checks


def raw(q, arm):
    return {
        **q[arm],
        "id": q["id"],
        "prompt_sha": q["prompt_sha"],
        "weight": pairs.WEIGHTS[arm],
    }


class Wording(unittest.TestCase):
    def test_registered_orders(self):
        rows = w.panel()
        self.assertIn(ex.sha(ex.encode(rows)).encode(), read("WORDING.md"))
        prior = [
            q
            for name in (
                "forms",
                "smol-pilot",
                "pairs",
                "retention",
                "replication",
                "position",
            )
            for q in ex.lines(read(name + ".jsonl"))
        ]
        prior += pairs.panel(110) + retention.panel(113) + position.panel(115)
        seen = {
            tuple(pairs.finish_order(q["prompt"])) for q in prior if q["task"] == "race"
        }
        self.assertEqual(len({q["prompt"] for q in rows}), 96)
        self.assertEqual(len({q["id"] for q in rows}), 96)
        self.assertEqual(pairs.controls(rows), (rows[:8] + rows[-8:])[::-1])
        for i in range(0, len(rows), 8):
            group = rows[i : i + 8]
            order = tuple(group[0]["order"])
            self.assertNotIn(order, seen)
            seen.add(order)
            self.assertEqual({q["expected"] for q in group}, {order[1], order[3]})
            for q in group:
                p = q["prompt"]
                self.assertEqual(q["prompt_sha"], ex.sha(p.encode()))
                actual, facts = solve(p)
                self.assertEqual(actual, order)
                self.assertEqual(
                    q["expected"], order[1] if "second?" in p else order[3]
                )
                x, y = order[:2] if q["last"] == "top" else order[2:4]
                self.assertEqual(
                    facts[-1],
                    (x, "beat", y) if q["wording"] == "beat" else (y, "lost to", x),
                )
                self.assertTrue(all(f[1] == "beat" for f in facts[:-1]))
                if q["wording"] == "beat":
                    (other,) = [
                        r
                        for r in group
                        if r["case"] == q["case"]
                        and r["last"] == q["last"]
                        and r["wording"] == "lost"
                    ]
                    self.assertEqual(
                        p.replace(f"{x} beat {y}.", f"{y} lost to {x}."),
                        other["prompt"],
                    )

    def test_balance(self):
        for seed in (116, 117, 302):
            rows = w.panel(seed)
            for place in ("second?", "fourth?"):
                cells = [
                    (q["last"], q["wording"]) for q in rows if place in q["prompt"]
                ]
                for i in range(4):
                    self.assertEqual(
                        Counter(cells[i::4]), dict.fromkeys(w.CONDITIONS, 3)
                    )
                transitions = Counter(
                    pair
                    for i, pair in enumerate(itertools.pairwise(cells))
                    if i % 4 != 3
                )
                self.assertEqual(
                    transitions,
                    dict.fromkeys(itertools.permutations(w.CONDITIONS, 2), 3),
                )

    def test_solved_and_swapped_bibs(self):
        rows = perfect()
        self.assertTrue(
            all(
                c["solved"] == 12
                for v in w.score(rows, "trial")["counts"].values()
                for c in v.values()
            )
        )
        for q in rows:
            idx = 0 if q["last"] == "top" else 2
            q["trial"]["text"] = q["order"][idx + int(q["wording"] == "lost")]
        s = w.score(rows, "trial")
        for end in w.ENDS:
            moves = s["wording"][end]
            self.assertEqual(len(moves["patterns"]["first"]), 24)
            self.assertEqual(len(moves["changed"]), 24)
            self.assertEqual(len(moves["fixed"]), 12)
            self.assertEqual(s["counts"][end]["lost"]["solved"], 0)
        self.assertEqual(
            w.predictions(s), {"beat": True, "lost": False, "specificity": False}
        )

    def test_six_patterns(self):
        for end, base in (("top", 0), ("middle", 2)):
            order = ["1", "2", "3", "4", "5"]
            a, b = order[base : base + 2]
            for x, y, label in (
                (a, a, "earlier"),
                (b, b, "later"),
                (a, b, "first"),
                (b, a, "second"),
                (a, "5", "other"),
                (a, None, "invalid"),
            ):
                self.assertEqual(w.pattern(order, end, x, y), label)

    def test_prediction_boundary_and_missing_replies(self):
        rows = perfect()
        for i, q in enumerate(rows):
            if q["last"] == "top" and i < 24:
                q["trial"]["text"] = q["order"][0]
        self.assertTrue(all(w.predictions(w.score(rows, "trial")).values()))
        targets = [q for q in rows if q["last"] == "top" and q["wording"] == "lost"]
        targets[0]["trial"]["finish"] = "length"
        targets[1]["trial"]["text"] = '{"answer":42}'
        s = w.score(rows, "trial")
        self.assertEqual(
            w.predictions(s), {"beat": True, "lost": False, "specificity": False}
        )
        self.assertEqual(s["wording"]["top"]["comparable"], 22)
        self.assertEqual(len(s["wording"]["top"]["patterns"]["invalid"]), 2)
        targets[2]["trial"]["text"] = "true"
        self.assertIsNone(w.predictions(w.score(rows, "trial")))

    def test_bind_controls(self):
        rows, checks = evidence()
        self.assertEqual(
            w.report(rows, checks)["cross"],
            {
                "comparable": 96,
                "changed": [],
                "kept": [q["id"] for q in rows],
                "lost": [],
                "fixed": [],
            },
        )
        rows[31]["gsq"]["input_sha"] = "0" * 64
        self.assertIsNone(w.report(rows, checks)["predictions"])
        rows, checks = evidence()
        checks["reverse"]["gsq"][1]["text"] = "0"
        self.assertIsNone(w.report(rows, checks)["predictions"])
        for k, bad in (("weight", "wrong"), ("id", "wrong"), ("tokens_sha", "b" * 64)):
            altered = deepcopy(checks)
            altered["reverse"]["gsq"][1][k] = bad
            with self.assertRaises(ValueError):
                w.report(rows, altered)
        for k in ("expected", "prompt", "last", "wording"):
            changed = deepcopy(rows)
            changed[0][k] = "wrong"
            with self.assertRaises(ValueError):
                w.report(changed, checks)
        with self.assertRaises(ValueError):
            w.score(rows[:-1] + [rows[0]], "ora")

    def test_export_and_resume(self):
        rows, checks = evidence()
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            with self.assertRaises(ValueError):
                collect_pairs.pending("gemma", folder / "gemma", False, wording=True)
            for arm in w.ARMS:
                out = folder / arm
                out.mkdir()
                records = [raw(q, arm) for q in rows]
                (out / "primary.jsonl").write_bytes(ex.encode(records[:61]))
                work = collect_pairs.pending(arm, out, True, wording=True)
                self.assertEqual([x[2] for x in work], [61, 0])
                (out / "primary.jsonl").write_bytes(ex.encode(records))
                (out / "reverse.jsonl").write_bytes(ex.encode(checks["reverse"][arm]))
                self.assertEqual(
                    collect_pairs.pending(arm, out, True, wording=True), []
                )
            pairs_study.export(folder, "wording", w.panel(), w.ARMS, w.report)
            self.assertEqual(ex.lines((folder / "wording.jsonl").read_bytes()), rows)
            self.assertEqual(
                json.loads((folder / "wording-checks.json").read_bytes()), checks
            )
            with self.assertRaises(ValueError):
                pairs_study.export(folder, "wording", w.panel(), w.ARMS, w.report)

    def test_local_reports(self):
        answers = [{**cli.identity(q), **q["trial"]} for q in perfect(117)]
        edited = deepcopy(answers)
        edited[0]["text"] = "<img src=x>"
        edited[1]["text"] = "0"
        rows, stats = cli.evaluate(117, edited[::-1], answers, suite="wording")
        self.assertEqual(
            stats["cross"],
            {
                "comparable": 95,
                "changed": [edited[1]["id"]],
                "kept": [q["id"] for q in answers[2:]],
                "lost": [edited[0]["id"], edited[1]["id"]],
                "fixed": [],
            },
        )
        body = wording_reader.page(rows, ["reference", "trial"], 117).decode()
        self.assertNotIn("<img", body)
        self.assertIn("&lt;img src=x&gt;", body)
        self.assertNotIn("Registered plan", body)
        with self.assertRaises(ValueError):
            cli.evaluate(116, answers, suite="wording")

    def test_equal_totals_can_hide_a_lost_answer(self):
        rows, _ = evidence()
        rows[0]["ora"].update(text="", finish="length")
        rows[1]["gsq"]["text"] = "0"
        rows[2]["ora"]["text"] = "0"
        rows[2]["gsq"]["text"] = "1"
        cross = w.measure(rows, w.ARMS)["cross"]
        self.assertEqual(cross["fixed"], [rows[0]["id"]])
        self.assertEqual(cross["lost"], [rows[1]["id"]])
        self.assertEqual(cross["kept"], [r["id"] for r in rows[3:]])
        self.assertEqual(cross["changed"], [r["id"] for r in rows[1:3]])
        self.assertEqual(cross["comparable"], 95)
        reverse = w.measure(rows, w.ARMS[::-1])["cross"]
        self.assertEqual(
            reverse, {**cross, "lost": cross["fixed"], "fixed": cross["lost"]}
        )
        page = wording_reader.page(rows, w.ARMS, 116).decode()
        self.assertIn("Ora alone correct on 1", page)
        self.assertIn("GSQ alone correct on 1", page)


if __name__ == "__main__":
    unittest.main()
