# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild the registered tests and check the endpoints of every decision."""

import argparse
import json
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import budget as b
import budget_reader as reader
import budget_study as study
import equations
import run_lectio as cli
from lectio import ex, read


class Design(unittest.TestCase):
    def test_only_repeat(self):
        q = equations.questions()[20]
        a = re.findall(r"\d+", q["prompt"])
        line = "{} - {} + {} - {} = ".format(*a) + q["expected"]
        q["first"] = {"text": line + "\n\n" + q["expected"], "finish": "stop"}
        q["second"] = {"text": line, "finish": "stop"}
        for arms in (("first", "second"), ("second", "first")):
            self.assertTrue(study.repeat_only(q, arms))
        for text in (
            line + "\n00",
            line.replace(" - ", "-"),
            line + "\n" + q["expected"],
            "Answer " + line,
        ):
            q["second"]["text"] = text
            self.assertFalse(study.repeat_only(q, ("first", "second")))
        q["second"] = {"text": line, "finish": "length"}
        self.assertFalse(study.repeat_only(q, ("first", "second")))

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


class Local(unittest.TestCase):
    def test_blind(self):
        for seed in (101, 102):
            prompts = cli.prompts(seed, budget=True)
            for q, record in zip(b.panel(seed), prompts, strict=True):
                self.assertEqual(set(record), {"id", "prompt", "prompt_sha", "limit"})
                self.assertEqual(record["id"], q["id"])
                self.assertEqual(record["prompt_sha"], ex.sha(q["prompt"].encode()))
                self.assertEqual(record["limit"], q["limit"])

    def test_resume_and_limits(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(cli.trial, "request") as ask,
        ):
            args = argparse.Namespace(
                seed=102,
                model="example",
                out=Path(tmp) / "run",
                url=cli.trial.URL,
                resume=False,
                budget=True,
            )
            ok = {"text": "88", "finish": "stop"}
            ask.side_effect = [ok] * 41 + [TimeoutError()]
            with self.assertRaises(TimeoutError):
                cli.run(args)
            saved = args.out.read_bytes()
            self.assertEqual(len(ex.lines(saved)), 41)
            self.assertEqual(
                [x.kwargs["limit"] for x in ask.call_args_list], [8] * 40 + [64] * 2
            )
            args.resume = True
            for field, value in (
                ("limit", 8),
                ("prompt_sha", "0" * 64),
                ("model", "other"),
                ("seed", 103),
                ("finish", "error"),
            ):
                data = ex.lines(saved)
                data[-1][field] = value
                args.out.write_bytes(ex.encode(data))
                with self.assertRaises(ValueError):
                    cli.run(args)
            self.assertEqual(ask.call_count, 42)
            args.out.write_bytes(saved)
            ask.side_effect = [ok] * 79
            replies = cli.run(args)
            self.assertEqual(len(replies), 120)
            self.assertEqual(cli.run(args), replies)
            self.assertEqual(ask.call_count, 121)
            self.assertEqual([r["limit"] for r in replies], [8] * 40 + [64] * 80)
            cli.evaluate(args.seed, list(reversed(replies)), budget=True)
            for invalid in (
                replies[1:],
                replies[:-1] + replies[:1],
                replies[:-1] + [{**replies[-1], "limit": 8}],
            ):
                with self.assertRaises(ValueError):
                    cli.evaluate(args.seed, invalid, budget=True)

    def test_untrusted_report(self):
        attack = '</pre><img src=x onerror="alert(1)">'
        replies = [
            {
                **cli.identity(q),
                "text": attack,
                "finish": "stop",
                "model": attack,
                "url": cli.trial.URL,
            }
            for q in b.panel()
        ]
        rows, stats = cli.evaluate(101, replies, budget=True)
        self.assertEqual(stats["balance"]["long"]["trial"]["format"], 20)
        page = reader.page(rows, ["trial"], 101).decode()
        self.assertNotIn(attack, page)
        self.assertIn("&lt;img", page)
        self.assertNotIn(cli.trial.URL, page)
        self.assertNotIn("predictions", page)
        self.assertEqual(page.count('class="case"'), 40)


class Evidence(unittest.TestCase):
    def test_rebuild(self):
        for name in ("budget", "equations"):
            replica = name == "equations"
            rows, stats = study.verify(replication=replica)
            self.assertEqual(len(rows), 40 if replica else 120)
            self.assertEqual(sum(r["reused"] for r in rows), 0 if replica else 20)
            checks = json.loads(read(f"{name}-checks.json"))
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                for arm, probe in checks["probes"].items():
                    (folder / f"{arm}.json").write_bytes(ex.encode([probe]))
                    data = [
                        {"id": r["id"], "limit": r["limit"], **r[arm]}
                        for r in rows
                        if not r["reused"]
                    ]
                    (folder / f"raw-{arm}.jsonl").write_bytes(ex.encode(data))
                for key, data in study.assemble(folder, replication=replica).items():
                    self.assertEqual(data, read(key))
                self.assertEqual(len(list(folder.iterdir())), 6)
                target = folder / "raw-muse.jsonl"
                target.write_bytes(
                    ex.encode(list(reversed(ex.lines(target.read_bytes()))))
                )
                with self.assertRaisesRegex(ValueError, "order"):
                    study.assemble(folder, replication=replica)
            for task, group in stats["scores"].items():
                for mode, cell in group.items():
                    cases = [r for r in rows if r["task"] == task and r["mode"] == mode]
                    sets = []
                    for arm in study.PAIR:
                        totals = cell[arm]
                        self.assertEqual(
                            sum(totals[k] for k in ("right", "wrong", "cut", "format")),
                            20,
                        )
                        correct = {
                            q["id"]
                            for q in cases
                            if q[arm]["finish"] == "stop"
                            and (q[arm]["text"].strip().splitlines() or [""])[
                                -1
                            ].strip()
                            == q["expected"]
                        }
                        self.assertEqual(len(correct), totals["right"])
                        sets.append(correct)
                    self.assertEqual(
                        (cell["fixed"], cell["lost"]),
                        (len(sets[1] - sets[0]), len(sets[0] - sets[1])),
                    )

    def test_controls(self):
        for name in ("budget", "equations"):
            replica = name == "equations"
            receipt = json.loads(read(f"{name}-checks.json"))
            rows = ex.lines(read(name + ".jsonl"))

            rows[-1]["off"]["text"] += "!"
            self.assertIsNone(
                study.report(rows, receipt, replication=replica)["predictions"]
            )
            rows[-1]["iconoclast"]["tokens"] = 65
            with self.assertRaisesRegex(ValueError, "token"):
                study.report(rows, receipt, replication=replica)
            rows = ex.lines(read(name + ".jsonl"))
            rows[-1]["iconoclast"]["input_sha"] = "bad"
            with self.assertRaisesRegex(ValueError, "input"):
                study.report(rows, receipt, replication=replica)
            rows = ex.lines(read(name + ".jsonl"))
            if not replica:
                rows[40]["iconoclast"]["text"] = "!" + rows[40]["iconoclast"]["text"]
                result = study.report(rows, receipt, replication=replica)
                self.assertIsNone(result["predictions"])
                self.assertTrue(result["mismatches"]["prefix"])
                rows[0]["muse"]["text"] = "changed"
                with self.assertRaisesRegex(ValueError, "pilot"):
                    study.report(rows, receipt, replication=replica)
            receipt["probes"]["off"] = receipt["probes"]["iconoclast"]
            with self.assertRaisesRegex(ValueError, "return"):
                study.report(rows, receipt, replication=replica)


if __name__ == "__main__":
    unittest.main()
