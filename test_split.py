# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test separate questions, scoring and exact first-use accounting."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from itertools import product
from pathlib import Path

import ask_split
import change_report as paired
import change_study as change
import commercial
import split
import split_report as report
import split_study as study
import study_cli
from research.split import verify
from test_neutral import result


def reply(value):
    return {"text": value, "limited": False}


def perfect(cases):
    rows = []
    for case in cases:
        row = []
        for view in study.VIEWS:
            for arm in change.ARMS:
                a, b = paired.target(case, arm)
                row.append(
                    reply(
                        {"joint": f"A {a} B {b}", "A": a, "B": b}[view.split("-")[-1]]
                    )
                )
        rows.append(row)
    return rows


class Split(unittest.TestCase):
    def test_questions(self):
        cases = study.examples()
        for rule in change.numeric.BOUNDS:
            self.assertEqual(
                sorted(paired.target(c, "start") for c in cases if c["rule"] == rule),
                [list(x) for x in product(("NO", "YES"), repeat=2)],
            )
        items = list(report.examples())
        self.assertEqual(len(items), 720)
        self.assertEqual(len({x["id"] for x in items}), 720)
        self.assertEqual(len({x["prompt"] for x in items}), 576)
        self.assertTrue(
            set(map(change.claim, cases)).isdisjoint(
                map(change.claim, change.examples())
            )
        )
        for c in cases:
            for arm in change.ARMS:
                self.assertEqual(
                    study.question(c, "joint", arm), change.question(c, arm)
                )
                for label in "AB":
                    full = study.question(c, "focus-" + label, arm)
                    self.assertEqual(
                        study.question(c, "solo-" + label, arm),
                        "\n".join(
                            x
                            for x in full.splitlines()
                            if not x.startswith("AB"[int(label == "A")] + ": ")
                        ),
                    )
            for u, v, i in change.EDGES:
                for view in study.VIEWS:
                    a, b = [study.question(c, view, state) for state in (u, v)]
                    self.assertEqual(
                        sum(x != y for x, y in zip(a, b, strict=True)),
                        int(view != "solo-" + "AB"[1 - i]),
                    )

    def test_scoring(self):
        c = study.examples()
        z = report.summarize(c, perfect(c))
        for m, n in zip(report.METHODS, (144, 288, 288, 144), strict=True):
            self.assertEqual(z["costs"][m], {"calls": n})
            self.assertEqual(len(z[m]["complete"]), 24)
            self.assertEqual(len(z[m]["control"]), 48)
            self.assertEqual(len(z[m]["update"]), 96)
        self.assertFalse(report.passes(z))
        self.assertIsNone(report.efficient(z, "solo"))
        self.assertEqual(z["duplicates"], [])

    def test_cache_never_picks_correct_reply(self):
        cases = study.examples()[:1]
        rows = perfect(cases)
        rows[0][study.ARMS.index("solo-B-start")]["limited"] = True
        s = report.summarize(cases, rows)
        self.assertEqual(s["solo"]["invalid"], ["1-start"])
        self.assertEqual(s["reuse"]["invalid"], ["1-start", "1-a", "1-same-a"])
        self.assertEqual(len(s["duplicates"]), 2)
        self.assertEqual(len(s["solo"]["update"]), 2)
        self.assertEqual(s["reuse"]["update"], ["1-2"])
        self.assertEqual(len(s["focus"]["update"]), 4)
        self.assertIsNone(report.word(reply("YES.")))
        self.assertIsNone(report.word(dict(reply("YES"), status="blocked")))
        self.assertEqual(report.word(reply(" YES\n")), "YES")

    def test_decision(self):
        cases = study.examples()[:1]
        rows = perfect(cases)
        rows[0][0] = reply("invalid")
        result = report.summarize(cases, rows)
        result["misses"] = []
        result["costs"]["joint"].update(input=9, output=1)
        result["costs"]["solo"].update(input=18, output=2)
        self.assertTrue(report.passes(result))
        result["costs"]["solo"]["output"] += 1
        self.assertFalse(report.passes(result))
        result["costs"]["solo"]["output"] -= 1
        for field in ("control", "update", "invalid", "drift"):
            bad = deepcopy(result)
            bad["changes"]["solo"][field][
                "lost" if field in ("control", "update") else "gained"
            ].append("id")
            self.assertFalse(report.passes(bad))
        self.assertFalse(report.passes({**result, "misses": [1]}))


class Personal(unittest.TestCase):
    def test_isolation(self):
        rows = list(ask_split.records())
        self.assertEqual(len(rows), 144)
        cases = study.examples()
        for i, row in enumerate(rows):
            n, j = divmod(i, 6)
            for view, text in ask_split.prompts(row).items():
                kind = "joint" if view == "joint" else "solo-" + view
                self.assertEqual(text, study.question(cases[n], kind, change.ARMS[j]))

        def mock(prompt):
            return [5], reply("NO" if prompt.startswith("A: ") else "YES")

        z = ask_split.ask(rows, mock, compare=True)
        self.assertEqual(len(z["calls"]), 288)
        self.assertEqual(len(z["results"]), 144)
        self.assertEqual(z["results"][0]["calls"], {"joint": 0, "A": 1, "B": 2})
        self.assertEqual(z["results"][1]["calls"], {"joint": 3, "A": 4, "B": 2})
        records = rows[:2]
        self.assertEqual(len(ask_split.ask(records, mock)["calls"]), 3)
        self.assertEqual(len(ask_split.ask(records, mock, fresh=True)["calls"]), 4)
        other = dict(rows[0], claim="Other claim")
        self.assertEqual(
            len(ask_split.ask([rows[0], other, rows[0]], mock)["calls"]), 6
        )
        for bad in [
            {},
            dict(rows[0], A=""),
            dict(rows[0], claim="x\ny"),
            dict(rows[0], B=2),
            dict(rows[0], other=True),
        ]:
            with self.assertRaises(ValueError):
                ask_split.prompts(bad)

    def test_invalid_is_retained(self):
        def limited(prompt):
            return [3], dict(reply("YES"), limited=True)

        z = ask_split.ask(list(ask_split.records())[:2], limited)
        self.assertEqual(len(z["calls"]), 3)
        self.assertIsNone(z["results"][1]["B"])
        self.assertEqual(z["results"][1]["calls"]["B"], 1)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "calls"
            spec = {"model": "demo", "questions": "fixed"}
            ask_split.checkpoints(p, spec)

            def miss():
                self.fail("Saved generation ran twice")

            first = ask_split.record(p, 1, "same", lambda: [reply("YES")], True)
            ask_split.checkpoints(p, spec)
            self.assertEqual(ask_split.record(p, 1, "same", miss, True), first)
            with self.assertRaises(ValueError):
                ask_split.checkpoints(p, {**spec, "model": "other"})
            with self.assertRaises(ValueError):
                ask_split.record(p, 1, "new", miss, True)
            (p / "call-01.json").rename(p / "call-02.json")
            with self.assertRaises(ValueError):
                ask_split.checkpoints(p, spec)

    def test_saved_replies(self):
        rows = [
            {"id": e["id"], "reply": e["expected"], "limited": False}
            for e in report.examples()
        ]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            source = p / "in.jsonl"
            out = p / "out"
            rows[0]["reply"] = "</script><img src=x>"
            source.write_text("\n".join(map(json.dumps, reversed(rows))))
            with redirect_stdout(StringIO()):
                self.assertEqual(
                    split.main(["--replies", str(source), "--out", str(out)]), 0
                )
            s = study.read(out / "scores.json")
            self.assertEqual(s["joint"]["invalid"], ["1-start"])
            self.assertEqual(len(s["solo"]["update"]), 96)
            self.assertNotIn("input", s["costs"]["solo"])
            self.assertNotIn("</script><img", (out / "index.html").read_text())
            self.assertIsNone(s["misses"])
            source.write_text(source.read_text() + "\n" + json.dumps(rows[0]))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                report.imported(source)

    def test_accidental_duplicates(self):
        for kwargs in (
            {},
            {"request_ids": ["id", "id"]},
            {"request_ids": ["id"]},
            {"request_ids": ["", "id"]},
        ):
            with self.assertRaises(ValueError):
                commercial.prepare(["same", "same"], "openai", "demo", **kwargs)

    def test_provider_order(self):
        cases = study.examples()
        for provider in ("openai", "anthropic", "gemini"):
            requests = study_cli.provider_batch(
                study.questions(cases),
                provider,
                "demo",
                12,
                request_ids=(x["id"] for x in report.examples()),
            )
            self.assertEqual(len(requests), 720)
            self.assertNotIn('"expected"', commercial.export(requests, provider))
            replies = [
                result(
                    provider, k, item["expected"], item["id"] == "split-01-solo-b-start"
                )
                for k, item in zip(requests, report.examples(), strict=True)
            ]
            rows, _ = study_cli.responses(
                requests,
                provider,
                "demo",
                map(json.dumps, reversed(replies)),
                12,
                None,
                30,
            )
            s = report.summarize(cases, rows)
            self.assertEqual(s["solo"]["invalid"], ["1-start"])
            self.assertEqual(s["reuse"]["invalid"], ["1-start", "1-a", "1-same-a"])
            self.assertEqual(len(s["joint"]["update"]), 96)
            with self.assertRaises(ValueError):
                study_cli.responses(
                    requests,
                    provider,
                    "demo",
                    map(json.dumps, replies[1:]),
                    12,
                    None,
                    30,
                )


class Evidence(unittest.TestCase):
    def test_registered_counts(self):
        results = report.report()
        with redirect_stdout(StringIO()):
            verify.verify(results)
        self.assertFalse(results["passed"])
        for h in ("cpu", "gpu"):
            z = results["hosts"][h]
            self.assertEqual(z["misses"], [])
            self.assertEqual(z["duplicates"], [])
            self.assertEqual(z["changes"]["solo"]["update"]["lost"], ["9-4"])
            self.assertEqual(z["changes"]["solo"]["control"]["lost"], ["3-5"])
            self.assertEqual(z["solo"], z["reuse"])
            self.assertTrue(report.efficient(z, "solo"))
            self.assertFalse(report.passes(z))
        self.assertEqual(results["hosts"]["small"]["costs"]["reuse"]["calls"], 144)

    def test_reject_tampering(self):
        cpu = verify.load("cpu")
        mutated = deepcopy(cpu)
        mutated["groups"][0]["trials"][3]["mask_sha256"] = "broken"
        with self.assertRaises(ValueError):
            report.audit("cpu", mutated, verify.load("pieces"))
        with self.assertRaises(AssertionError):
            verify.check("cpu", mutated)
        serial = verify.load("serial-cpu")
        serial["results"][1]["calls"]["B"] = 0
        with self.assertRaises(AssertionError):
            verify.serial("cpu", cpu, serial)
        diagnostic = verify.load("order-cpu")
        diagnostic["calls"][0]["input"] = "wrong"
        with self.assertRaises(AssertionError):
            verify.order(cpu, diagnostic)

    def test_follow_up(self):
        for h in ("gpu", "cpu"):
            order = verify.order(verify.load(h), verify.load("order-" + h))
            self.assertEqual(
                order["totals"],
                {"above": [1, 6, 6], "below": [6, 0, 6], "within": [12, 12, 12]},
            )
            self.assertEqual(len([v for v in order["items"] if v[4] != v[5]]), 11)
            self.assertEqual(order["changed"], [])
