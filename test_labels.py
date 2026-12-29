# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check label assignment, the independent replay and private imports."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path

import ask_pair
import commercial
import labels
import labels_report as report
import labels_study as study
import study_cli
from research.labels import verify
from test_neutral import result


def reply(text, limited=False):
    return {"text": text, "limited": limited}


def perfect(cases):
    return [
        [reply(report.expected(c, arm[-1], arm.split("-")[0])) for arm in study.ARMS]
        for c in cases
    ]


class Orders(unittest.TestCase):
    def setUp(self):
        self.cases = study.examples()
        self.c = self.cases[0]

    def test_instruction_only_changes_labelled_prompts(self):
        changed = study.instruct(self.cases, "Judge {a} then {b}.")
        self.assertNotIn("instruction", self.c)
        for v in ("plain", "plain_rev"):
            self.assertEqual(
                study.question(changed[0], v, "B"), study.question(self.c, v, "B")
            )
        self.assertTrue(
            study.question(changed[0], "cross", "B").endswith("Judge 3 then 5.")
        )
        for bad in [
            "{a}",
            "{b} {a}",
            "{x} {b}",
            "{a} {b} {a}",
            "{a.name} {b}",
            "{{a}} {b}",
        ]:
            with self.assertRaises(ValueError):
                study.instruct(self.cases, bad)
        with self.assertRaises(ValueError):
            labels.main(
                ["--instruction", "{a} {b}", "--replies", "input", "--out", "unused"]
            )

    def test_orders_change_independently(self):
        notes = [(5, 3), (3, 5), (5, 3), (3, 5), (5, 3), (3, 5)]
        values = [(5, 3), (3, 5), (5, 3), (3, 5), (3, 5), (5, 3)]
        for view, (a, b), (x, y) in zip(study.VIEWS, notes, values, strict=True):
            text = study.question(self.c, view, "B")
            self.assertIn(f"{a} or {b} easels.", text)
            self.assertEqual(study.order(self.c, view, "B"), [x, y])
            if view in report.LABELS:
                self.assertTrue(text.endswith(f"{x} X {y} X"))
            else:
                self.assertEqual(
                    text,
                    study.prior.question(self.c, "both" if a == 5 else "back", "B"),
                )
            expected = report.expected(self.c, "B", view)
            self.assertEqual(
                report.parse(self.c, "B", view, reply(expected)), ["YES", "NO"]
            )
        with self.assertRaises(ValueError):
            study.order(self.c, "bad", "A")

    def test_fail_closed(self):
        for text in (
            "3 NO 5 YES",
            "5 YES 5 NO",
            "05 YES 3 NO",
            "5 YES 3",
            "5 YES 3 UNKNOWN",
            "5 yes 3 NO",
            "5 YES 3 NO.",
            "5 YES\n3 NO",
            "5 YES  3 NO",
            "5 YES 3 NO extra",
            "",
        ):
            self.assertIsNone(report.parse(self.c, "B", "label", reply(text)))
        for v in study.VIEWS:
            text = report.expected(self.c, "B", v)
            self.assertIsNone(report.parse(self.c, "B", v, reply(text, True)))
            self.assertIsNone(
                report.parse(self.c, "B", v, {**reply(text), "status": "blocked"})
            )

    def test_all_keys_against_independent_parser(self):
        truths, values = verify.inputs()
        for row in report.examples():
            key = str(row["row"]) + "-" + row["letter"]
            self.assertEqual(
                verify.parse(row["expected"], values[key], row["view"]), truths[key][0]
            )
        score = report.summary(self.cases, perfect(self.cases))
        for group in ("original", "shifted"):
            s = score[group]
            self.assertEqual(len(s["four"]["exact"]), 54)
            self.assertEqual(len(s["four"]["mixed"]), 18)
            self.assertEqual(s["note"], {"valid": 108, "changed": 0})
            self.assertEqual(s["request"], s["note"])
        self.assertIsNone(score["misses"])
        self.assertFalse(report.passes(score))

    def test_vertical_and_horizontal_swaps(self):
        cases = study.validate([self.c])
        for views, field in [
            (("label", "cross"), "note"),
            (("label", "cross_rev"), "request"),
        ]:
            rows = perfect(cases)
            for view in views:
                rows[0][study.ARMS.index(view + "-B")] = reply(
                    "3 NO 5 NO" if view == "cross" else "5 NO 3 NO"
                )
            s = report.summary(cases, rows)["original"]
            self.assertEqual(s[field], {"valid": 6, "changed": 2})
            self.assertEqual(
                s["request" if field == "note" else "note"], {"valid": 6, "changed": 0}
            )
            self.assertEqual(s["label"]["label"]["new_errors"], ["1-B"])
            self.assertNotIn("1-B", s["four"]["stable"])
        rows = perfect(cases)
        rows[0][study.ARMS.index("label-B")] = reply("bad")
        s = report.summary(cases, rows)["original"]
        self.assertEqual(s["note"], {"valid": 5, "changed": 0})
        self.assertEqual(s["request"], s["note"])
        self.assertNotIn("1-B", s["four"]["stable"])

    def test_consistent_error_with_correct_verdict(self):
        cases = study.validate([self.c])
        rows = perfect(cases)
        for v in report.LABELS:
            a, b = study.order(self.c, v, "B")
            wrong = f"{a} NO {b} YES" if a == 5 else f"{a} YES {b} NO"
            rows[0][study.ARMS.index(v + "-B")] = reply(wrong)
        s = report.summary(cases, rows)["original"]
        self.assertEqual(s["four"]["wrong"], ["1-B"])
        self.assertEqual(s["label"]["label"]["verdict"], 3)
        self.assertEqual(s["label"]["label"]["exact"], 2)
        self.assertFalse(s["label"]["mixed"])

    def test_ask_no_key(self):
        c = ask_pair.custom(self.c["fact"], "5", "3", self.c["claim"])
        for texts, answer in [
            (["5 YES 3 NO"], "UNKNOWN"),
            (["5 YES 3 NO", "3 NO 5 YES", "3 NO 5 YES", "5 YES 3 NO"], "UNKNOWN"),
            (["5 YES 3 NO", "3 YES 5 NO", "3 NO 5 YES", "5 YES 3 NO"], "abstain"),
            (["5 NO 3 NO", "3 NO 5 NO", "3 NO 5 NO", "5 NO 3 NO"], "NO"),
            (["bad"] * 4, "abstain"),
        ]:
            seen = []

            def run(prompt, seen=seen, texts=texts):
                seen.append(prompt)
                return [5], reply(texts[len(seen) - 1])

            r = ask_pair.ask_labels(c, "A", run, check=len(texts) == 4)
            self.assertEqual(r["answer"], answer)
            self.assertEqual(
                seen, [study.question(c, v, "A") for v in report.LABELS[: len(texts)]]
            )
            self.assertEqual(len(r["calls"]), len(texts))


class Exchange(unittest.TestCase):
    def test_providers(self):
        cases = study.examples()
        for source in ("openai", "anthropic", "gemini"):
            batch = study_cli.provider_batch(study.questions(cases), source, "demo", 12)
            self.assertEqual(len(batch), 648)
            self.assertNotIn('"expected"', commercial.export(batch, source))
            values = [
                result(source, ident, x["expected"], x["id"] == "labels-01-cross_rev-b")
                for ident, x in zip(batch, report.examples(), strict=True)
            ]
            rows, settings = study_cli.responses(
                batch, source, "demo", map(json.dumps, reversed(values)), 12, None, 18
            )
            scores, html = labels.private(cases, "imported", rows, settings=settings)
            self.assertEqual(len(scores["original"]["four"]["exact"]), 53)
            self.assertEqual(
                scores["original"]["cross"]["cross_rev"]["invalid"], ["1-B"]
            )
            self.assertIn('"incomplete"', html)
            self.assertNotIn("input", scores["original"]["label"]["label"])
            with self.assertRaises(ValueError):
                study_cli.responses(
                    batch, source, "demo", map(json.dumps, values[:-1]), 12, None, 18
                )

    def test_duplicate_and_saved_replies(self):
        rows = [
            {"id": x["id"], "reply": x["expected"], "limited": False}
            for x in report.examples()
        ]
        rows[0]["reply"] = "</script><img src=x>"
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "source.jsonl"
            out = Path(tmp) / "saved"
            src.write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)))
            with redirect_stdout(StringIO()):
                self.assertEqual(
                    labels.main(["--replies", str(src), "--out", str(out)]), 0
                )
            self.assertNotIn("</script><img", (out / "index.html").read_text())
            self.assertEqual(
                report.read(out / "scores.json")["original"]["plain"]["plain"][
                    "invalid"
                ],
                ["1-A"],
            )
            with src.open("a") as f:
                print(json.dumps(rows[1]), file=f)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                report.imported(src)


class Saved(unittest.TestCase):
    def test_audit_and_decisions(self):
        data = report.load()
        results = report.report(data)
        with redirect_stdout(StringIO()):
            verify.verify(results)
        host = results["hosts"]["gpu"]
        self.assertFalse(report.passes(host))
        host["shifted"]["request"]["valid"] -= 1
        with self.assertRaises(AssertionError):
            verify.check_run("gpu", host, verify.load("pieces"))
        for h in ("cpu", "small"):
            raw = verify.load("serial-" + h)
            live = labels.live(h)
            self.assertEqual(len(live["decisions"]), 54)
            raw["records"]["1-A"]["calls"][0]["input"] = "bad"
            with self.assertRaises(AssertionError):
                verify.serial(h, raw)

    def test_separate_wording_check(self):
        data = verify.load("without-x")
        independent = verify.pilot(data)
        scores = report.summary(
            data["cases"], report.base.pairs(data, study.ARMS), data
        )
        self.assertEqual(scores, independent)
        data["cases"][0]["instruction"] = "changed"
        with self.assertRaises(AssertionError):
            verify.pilot(data)

    def test_changed_records(self):
        data = verify.load("gpu")
        pieces = verify.load("pieces")
        for arm in ("plain-A", "cross_rev-A"):
            broken = deepcopy(data)
            broken["groups"][0][arm][0][10] += 1
            with self.assertRaises(ValueError):
                report.audit("gpu", broken, pieces)
        variants = [data["groups"][0][v][0] for v in study.ARMS]
        report.check_inputs(variants)
        variants[study.ARMS.index("label-B")][3] += 1
        with self.assertRaises(ValueError):
            report.check_inputs(variants)
        broken = verify.load("gpu")
        broken["answers"][0]["text"] = "wrong"
        with self.assertRaises(ValueError):
            report.audit("gpu", broken, pieces)

    def test_gate_requires_clean_gains(self):
        cases = study.validate([study.examples()[0]])
        rows = perfect(cases)
        for row in rows:
            row[study.ARMS.index("plain-B")] = reply("YES YES")
        host = report.summary(cases, rows)
        self.assertFalse(report.passes(host))
        host["misses"] = []
        self.assertTrue(report.passes(host))
        for metric in ("both", "mixed"):
            broken = deepcopy(host)
            broken["shifted"]["label"][metric] = []
            self.assertFalse(report.passes(broken))
        host["original"]["label"]["label_rev"]["new_errors"] = ["1-A"]
        self.assertFalse(report.passes(host))
