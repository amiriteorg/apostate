# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independent answers, scoring boundaries and evidence checks for sample 107."""

import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import element_study
import elements
import field_names
import forms as f
import forms_reader
import forms_study as study
import prefix
import run_lectio as cli
from lectio import ex, read

NUMBERS = {
    "K": 19,
    "Ca": 20,
    "Mn": 25,
    "Fe": 26,
    "Cu": 29,
    "Zn": 30,
    "Ga": 31,
    "Ge": 32,
    "Br": 35,
    "Kr": 36,
    "Nb": 41,
    "Mo": 42,
}


def solve(task, text):
    if task == "race":
        after = dict(re.findall(r"(\d+) beat (\d+)", text))
        (first,) = after.keys() - set(after.values())
        bibs = [first]
        for _ in range(4):
            bibs.append(after[bibs[-1]])
        return int(bibs[1 if "second" in text else 3])
    if task == "python":
        values = json.loads(text.splitlines()[1].split(" = ")[1])
        start, end, step = map(int, re.search(r"range\(([^)]+)\)", text)[1].split(", "))
        return sum(values[i] for i in range(start, end, step))
    if task == "settings":
        workspace = text.rstrip("?").split()[-1]
        return int(re.findall(r"Owner sets " + workspace + r" to (\d+)", text)[-1])
    return NUMBERS[text.rstrip("?").split()[-1]]


def perfect(seed=107):
    rows = f.panel(seed)
    for q in rows:
        number = q["expected"]
        text = number if q["form"] == "plain" else '{"answer":' + number + "}"
        for arm in study.PAIR:
            q[arm] = {"text": text, "finish": "stop"}
    return rows


class Questions(unittest.TestCase):
    def test_registered_key(self):
        rows = f.panel()
        self.assertIn(ex.sha(ex.encode(rows)).encode(), read("FORMS.md"))
        for q in rows:
            text = q["prompt"].rsplit("\n", 1)[0]
            self.assertEqual(str(solve(q["task"], text)), q["expected"])

    def test_pairs_and_order(self):
        for seed in range(100, 130):
            rows = f.panel(seed)
            self.assertEqual(len(rows), 96)
            self.assertEqual(len({q["prompt"] for q in rows}), 96)
            for i in range(0, 96, 4):
                a, b, c, d = rows[i : i + 4]
                self.assertNotEqual(a["expected"], c["expected"])
                self.assertEqual(a["form"], d["form"])
                self.assertEqual(b["form"], c["form"])
                for x, y in ((a, b), (c, d)):
                    self.assertEqual(x["case"], y["case"])
                    self.assertEqual(x["expected"], y["expected"])
                    self.assertEqual({x["form"], y["form"]}, set(f.FORMS))
                    self.assertEqual(
                        x["prompt"].rsplit("\n", 1)[0], y["prompt"].rsplit("\n", 1)[0]
                    )
                    for q in (x, y):
                        self.assertEqual(
                            q["prompt"].rsplit("\n", 1)[1], f.FORMS[q["form"]]
                        )
                        self.assertEqual(q["limit"], 24)
                        self.assertEqual(q["prompt_sha"], ex.sha(q["prompt"].encode()))
                        self.assertRegex(q["expected"], r"^[1-9][0-9]$")

    def test_blind(self):
        prompts = cli.prompts(108, suite="forms")
        self.assertNotEqual(prompts, cli.prompts(107, suite="forms"))
        for p, q in zip(prompts, f.panel(108), strict=True):
            self.assertEqual(set(p), {"id", "prompt_sha", "prompt", "limit"})
            self.assertEqual(p, {k: q[k] for k in p})


class Grades(unittest.TestCase):
    def test_parser(self):
        item = {"form": "json", "expected": "21"}

        def mark(text, finish="stop"):
            return f.grade(item, {"text": text, "finish": finish})

        self.assertEqual(mark(' {"answer" : 21}\n'), ("right", "21"))
        self.assertEqual(mark('{"answer":-9}'), ("wrong", "-9"))
        self.assertEqual(mark('{"answer":21}', "length"), ("cut", None))
        for value in (
            "21",
            '"21"',
            '{"answer":"21"}',
            '\x60\x60\x60json\n{"answer":21}\n\x60\x60\x60',
        ):
            self.assertEqual(mark(value), ("other", "21"))
        for value in (
            "21.0",
            "target 21",
            "21 21",
            "021",
            "[21]",
            "null",
            "٢١",
            "NaN",
            '{"answer":1,"answer":21}',
            '{"answer":21,"more":0}',
            '{"answer":true}',
            '{"other":21}',
            '{"answer":[21]}',
            '[["answer",21]]',
        ):
            self.assertEqual(mark(value), ("unknown", None), value)
        item["form"] = "plain"
        self.assertEqual(mark("21"), ("right", "21"))
        self.assertEqual(mark('{"answer":21}'), ("other", "21"))

    def test_predeclared_limits(self):
        rows = perfect()
        plain = [q for q in rows if q["form"] == "plain"]
        obj = [q for q in rows if q["form"] == "json"]
        self.assertEqual(
            f.predictions(rows), {"json": True, "edit": True, "format": False}
        )
        for i in (0, 12):
            plain[i]["iconoclast"]["text"] = "1"
        self.assertTrue(f.predictions(rows)["edit"])
        self.assertFalse(f.predictions(rows)["format"])
        plain[1]["iconoclast"]["text"] = "2"
        self.assertFalse(f.predictions(rows)["edit"])
        for i in (0, 12):
            plain[i]["muse"]["text"] = "1"
        self.assertTrue(f.predictions(rows)["format"])
        for q in obj[-6:]:
            q["muse"]["text"] = "3"
        self.assertTrue(f.predictions(rows)["json"])
        self.assertTrue(f.predictions(rows)["edit"])
        obj[-7]["muse"]["text"] = "3"
        self.assertFalse(f.predictions(rows)["json"])
        self.assertIsNone(f.predictions(rows)["edit"])

    def test_strict_changes(self):
        rows = perfect()
        obj = [q for q in rows if q["form"] == "json"]
        for q, x, y in zip(
            obj[:5],
            ["1", None, "2", "3", None],
            [None, "1", "3", "3", None],
            strict=True,
        ):
            for arm, value in zip(study.PAIR, (x, y), strict=True):
                if value:
                    q[arm]["text"] = '{"answer":' + value + "}"
        obj[4]["iconoclast"]["text"] = obj[4]["expected"]
        scores = study.measure(rows, study.PAIR)
        self.assertEqual(
            scores["changes"]["edit"],
            {
                "fixed": ["race-1A/json"],
                "lost": ["race-1B/json"],
                "both_wrong": ["race-2A/json"],
                "same": 92,
                "excluded": ["race-3A/json"],
            },
        )
        self.assertEqual(
            scores["counts"]["race"]["json"]["iconoclast"]["recoverable"], 1
        )
        self.assertIn("race-3A", scores["changes"]["iconoclast"]["excluded"])


class Local(unittest.TestCase):
    def test_resume_and_binding(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(cli.trial, "request") as ask,
        ):
            args = SimpleNamespace(
                model="test",
                out=Path(root) / "answers",
                suite="forms",
                seed=108,
                resume=False,
                url=cli.trial.URL,
            )
            replies = [q["muse"] for q in perfect(108)]
            ask.side_effect = [*replies[:5], OSError()]
            with self.assertRaises(OSError):
                cli.run(args)
            args.resume = True
            args.suite = None
            with self.assertRaises(ValueError):
                cli.run(args)
            args.suite = "forms"
            ask.side_effect = replies[5:]
            records = cli.run(args)
            self.assertEqual(ask.call_count, 97)
            self.assertEqual([x.kwargs["limit"] for x in ask.call_args_list], [24] * 97)
            self.assertEqual(cli.run(args), records)
            self.assertEqual(len(records), 96)
            _, stats = cli.evaluate(108, records[::-1], suite="forms")
            self.assertEqual(stats["changes"]["trial"]["same"], 48)
            for bad in (
                records[1:],
                [records[1], *records[1:]],
                [dict(records[0], limit=23), *records[1:]],
            ):
                with self.assertRaises(ValueError):
                    cli.evaluate(108, bad, suite="forms")
            with self.assertRaises(ValueError):
                cli.evaluate("108", records, suite="forms")

    def test_html(self):
        text = "<img src=x onerror=alert(1)>"
        source = [{**cli.identity(q), **q["muse"], "model": text} for q in perfect()]
        source[1]["text"] = text
        rows, _ = cli.evaluate(107, source, suite="forms")
        page = forms_reader.page(rows, ["trial"], 107).decode()
        self.assertNotIn(text, page)
        self.assertEqual(page.count("&lt;img"), 2)
        self.assertNotIn("predicted", page)
        self.assertEqual(page.count('class="case"'), 48)
        self.assertIn('href="#race-1A"', page)


class Elements(unittest.TestCase):
    def test_pilot_exclusion(self):
        used = {q["expected"] for q in f.panel(108) if q["task"] == "recall"}
        fresh = elements.inputs()
        self.assertEqual(len(used), 12)
        self.assertEqual(len(fresh), 132)
        self.assertEqual(
            {q["expected"] for q in fresh}, set(map(str, range(11, 57))) - used - {"43"}
        )
        self.assertEqual(
            [q["case"] for q in fresh[::4]],
            [s for z, s in enumerate(f.ELEMENTS, 11) if str(z) not in used and z != 43],
        )

    def test_recorded_controls(self):
        rows, stats = element_study.verify()
        self.assertEqual(stats["replay_mismatches"], [])
        self.assertEqual(stats["prefix"]["control_failures"], [])
        self.assertEqual(stats["fields"]["drift"], [])
        self.assertEqual(len(stats["shifted_matches"]), 32)
        self.assertEqual(
            stats["predictions"], {"specific": False, "json": True, "protons": None}
        )
        replay = json.loads(read("smol-replay.json"))
        replay[0]["text"] += "!"
        self.assertIsNone(element_study.report(rows, replay)["predictions"])
        with self.assertRaises(ValueError):
            element_study.report(rows, replay[:-1])

    def test_read_scores_independently(self):
        def decode(logits):
            a, b = logits
            self.assertEqual((len(a), len(b)), (9, 10))
            return str(
                max(range(1, 10), key=lambda d: a[d - 1]) * 10
                + max(range(10), key=b.__getitem__)
            )

        old = ex.lines(read("prefix.jsonl"))
        new = ex.lines(read("fields.jsonl"))
        self.assertEqual(len(old), 33)
        self.assertEqual(
            [sum(decode(q[k]) == q["expected"] for q in old) for k in prefix.CELLS],
            [10, 26, 1, 27],
        )
        self.assertEqual(
            [sum(decode(q[k]) == q["expected"] for q in new) for k in field_names.KEYS],
            [26, 26, 0],
        )
        for q, r in zip(old, reversed(new), strict=True):
            self.assertEqual(q["symbol"], r["symbol"])
            self.assertEqual(q["plain_prefix"], r["answer"])
            self.assertEqual(decode(r["weight"]), "10")

    def test_controls_gate_claims(self):
        old = field_names.reference()
        new = ex.lines(read("fields.jsonl"))
        self.assertIsNone(field_names.measure(new, old, False)["predictions"])
        new[0]["answer"][0][0] += 1
        self.assertIsNone(field_names.measure(new, old, True)["predictions"])
        self.assertIsNone(prefix.measure(old, prefix.reference(), False)["predictions"])
        old[0]["json_prefix"][0][5] = 1000
        self.assertIsNone(prefix.measure(old, prefix.reference(), True)["predictions"])
        with self.assertRaises(ValueError):
            prefix.choose([[float("nan")] * 9, [0] * 10])
        self.assertEqual(prefix.choose([[1] * 9, [1] * 10]), "10")


if __name__ == "__main__":
    unittest.main()
