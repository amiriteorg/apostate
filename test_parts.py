# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the paired questions, follow-up policy and saved records."""

import contextlib
import copy
import io
import json
import tempfile
import unittest
from itertools import product
from pathlib import Path

import ask_pair
import commercial
import parts
import parts_report as report
import parts_study as study
import study_cli
from research.parts import verify
from test_neutral import result as provider_result


def ideal(cases):
    return [
        [
            {"text": report.keys(case, k)[v], "limited": False}
            for v in study.VIEWS
            for k in "ABC"
        ]
        for case in cases
    ]


class Questions(unittest.TestCase):
    def test_numeric_keys_and_prompts(self):
        for fresh in (False, True):
            cases = study.examples(fresh)
            self.assertEqual(
                verify.questions(fresh),
                {
                    f"{n}-{k}": report.keys(c, k)
                    for n, c in enumerate(cases, 1)
                    for k in "ABC"
                },
            )
            answers = report.summary(cases, ideal(cases))
            self.assertEqual(answers["matrix"]["correct"]["both"], 54)
            self.assertEqual(answers["no"]["correct"]["both"], 18)
            self.assertEqual(answers["follow"]["pair"]["calls"], 90)
            self.assertEqual(answers["follow"]["pair"]["correct"], 54)
            self.assertIsNone(answers["follow"]["pair"]["tokens"])
        case = study.examples(True)[12]
        self.assertIn("8 or 2 metres", study.question(case, "pair", "B"))
        self.assertIn("2 or 8 metres", study.question(case, "reverse", "B"))
        self.assertEqual(study.note(case, "first", "B"), "The tree is 8 metres tall.")
        self.assertIn("The selected code is B.", study.note(case, "code", "B"))

    def test_custom_cases(self):
        c = study.examples()[0]
        for edit in [
            {"fact": "no slot"},
            {"rule": "over"},
            {"limits": []},
            {"options": {**c["options"], "C": [6, 3]}},
            {"options": {**c["options"], "A": [4, 10]}},
            {"options": {**c["options"], "C": [9, 8]}},
        ]:
            with self.assertRaises(ValueError):
                study.validate([{**c, **edit}])
        self.assertEqual(study.validate([c]), [c])

    def test_strict_verdict(self):
        for text, expected in [
            (" YES\n", "YES"),
            ("YES.", "format"),
            ("no", "format"),
            ("UNKNOWN\nNO", "format"),
            ("", "format"),
        ]:
            self.assertEqual(report.label({"text": text, "limited": False}), expected)
        self.assertEqual(report.label({"text": "YES", "limited": True}), "cut")
        for status in ("blocked", "empty", "incomplete"):
            self.assertEqual(
                report.label({"status": status, "text": "NO", "limited": False}), status
            )
        self.assertEqual(report.join("NO", "YES"), "UNKNOWN")
        self.assertEqual(report.join("UNKNOWN", "YES"), "abstain")

    def test_all_followup_branches(self):
        values = (*report.KEYS, "format", "cut", "empty", "blocked", "incomplete")
        for p, a, b in product(values, repeat=3):
            for view, first, second in (
                ("pair", "first", "second"),
                ("reverse", "second", "first"),
            ):
                out, calls = report.trace({view: p, first: a, second: b}, view)
                self.assertEqual(
                    out, a if a == b and a in ("YES", "NO") and p == "UNKNOWN" else p
                )
                wanted = [view]
                if p == "UNKNOWN":
                    wanted.append(first)
                    if a in ("YES", "NO"):
                        wanted.append(second)
                self.assertEqual(calls, wanted)

    def test_mismatch_and_uncertain_singles(self):
        cases = study.examples()[:1]
        rows = ideal(cases)
        r = rows[0]
        r[6]["text"] = "YES"
        r[9]["limited"] = True
        r[7]["limited"] = True
        r[2], r[5] = r[5], r[2]
        s = report.summary(cases, rows)
        self.assertEqual(s["events"]["miss"], ["1-A"])
        self.assertEqual(s["events"]["missing_reverse"], ["1-A"])
        self.assertEqual(s["events"]["lucky"], ["1-C"])
        self.assertEqual(s["matrix"]["unscored"]["both"], 1)
        self.assertEqual(s["matrix"]["correct"]["wrong"], 1)
        self.assertEqual(s["changes"]["joined"]["gains"], ["1-A", "1-B"])
        r[0]["text"] = "UNKNOWN"
        r[1]["limited"] = True
        s = report.summary(cases, rows)
        self.assertEqual(s["matrix"]["wrong"]["wrong"], 1)
        self.assertEqual(s["matrix"]["unscored"]["unscored"], 1)
        self.assertEqual(s["events"]["miss"], [])

    def test_wrong_to_wrong_counts(self):
        cases = study.examples()[:1]
        rows = ideal(cases)
        for key in [0, 3]:
            rows[0][key]["text"] = "YES"
        rows[0][6]["text"] = "UNKNOWN"
        f = report.summary(cases, rows)["follow"]["pair"]
        self.assertEqual(f["new_errors"], ["1-A"])
        self.assertFalse(f["losses"])
        self.assertFalse(f["gains"])

    def test_shared_gain_required(self):
        cases = study.examples()[:1]
        rows = ideal(cases)
        rows[0][6]["text"] = rows[0][9]["text"] = "UNKNOWN"
        run = dict(**report.summary(cases, rows), stable=True)
        hosts = {h: copy.deepcopy(run) for h in study.HOSTS}
        self.assertEqual(
            report.decision(hosts), {"shared_gains": ["1-A"], "4b": True, "small": True}
        )
        hosts["gpu"]["follow"]["reverse"]["gains"] = ["1-B"]
        self.assertFalse(report.decision(hosts)["4b"])
        hosts["gpu"]["stable"] = False
        self.assertIsNone(report.shared(hosts))
        hosts["small"]["follow"]["pair"]["new_errors"] = ["1-B"]
        self.assertFalse(report.decision(hosts)["small"])


class Imports(unittest.TestCase):
    def test_saved_replies_by_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "input.jsonl"
            out = Path(tmp) / "out"
            rows = [
                {"id": q["id"], "reply": q["expected"], "limited": False}
                for q in reversed(list(report.examples(True)))
            ]
            rows[0]["reply"] = "</script><img src=x>"

            def write(data):
                p.write_text("".join(json.dumps(r) + "\n" for r in data))

            write(rows)
            with self.assertRaises(ValueError):
                report.imported(p)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    parts.main(["--holdout", "--replies", str(p), "--out", str(out)]), 0
                )
            s = json.loads((out / "scores.json").read_bytes())
            self.assertEqual(s["items"]["18-C"]["labels"]["code"], "format")
            self.assertEqual(s["controls"], "unverified")
            self.assertNotIn("stable", s)
            self.assertNotIn("</script><img", (out / "index.html").read_text())
            for bad in [
                rows[:-1],
                rows + [rows[0]],
                [dict(rows[0], limited=0), *rows[1:]],
            ]:
                write(bad)
                with self.assertRaises(ValueError):
                    report.imported(p, True)

    def test_provider_order_and_limits(self):
        cases = study.examples(True)
        keys = [q["expected"] for q in report.examples(True)]
        for provider in ("openai", "anthropic", "gemini"):
            batch = study_cli.provider_batch(
                study.questions(cases), provider, "demo", 12
            )
            self.assertEqual(len(batch), 270)
            self.assertNotIn('"expected"', commercial.export(batch, provider))
            lines = [
                json.dumps(provider_result(provider, k, keys[i], i == 0))
                for i, k in enumerate(batch)
            ]
            rows, settings = study_cli.responses(
                batch, provider, "demo", reversed(lines), 12, None, 15
            )
            self.assertEqual(rows[0][0]["status"], "incomplete")
            self.assertEqual(rows[0][0]["text"], keys[0])
            self.assertEqual(settings["requested_model"], "demo")
            s = report.summary(cases, rows)
            self.assertEqual(s["matrix"]["correct"]["unscored"], 1)
            self.assertEqual(s["matrix"]["correct"]["both"], 53)

    def test_reject_ambiguous_source(self):
        with self.assertRaises(ValueError):
            parts.main(["model", "--holdout", "--cases", "custom", "--out", "unused"])
        with self.assertRaises(ValueError):
            parts.main(["--resume", "--replies", "input", "--out", "unused"])


class IndividualCalls(unittest.TestCase):
    def test_prompts_and_stopping(self):
        case = ask_pair.custom(
            "The sign has {value} letters.",
            "7",
            "5",
            "The number of letters on the sign is odd.",
        )
        for answers, final in [
            (["UNKNOWN", "YES", "YES"], "YES"),
            (["NO"], "NO"),
            (["UNKNOWN", "UNKNOWN"], "UNKNOWN"),
            (["UNKNOWN", "YES", "NO"], "UNKNOWN"),
        ]:
            prompts = []

            def predict(text, answers=answers, prompts=prompts):
                value = answers[len(prompts)]
                prompts.append(text)
                return [2, 3], {"text": value, "limited": False}

            trial = ask_pair.ask_pair(case, "A", predict)
            self.assertEqual(trial["answer"], final)
            views = ["pair", "first", "second"][: len(answers)]
            self.assertEqual([x["view"] for x in trial["calls"]], views)
            self.assertEqual(
                prompts,
                [study.question(study.examples(True)[9], v, "C") for v in views],
            )
        with self.assertRaises(ValueError):
            ask_pair.custom("no placeholder", "x", "y", "claim")

    def test_recorded_paths(self):
        for h in ("cpu", "small"):
            data = verify.load(f"serial-{h}.json", True)
            counts, diff = verify.check_serial(h, data)
            reader = parts.live(h, report.report(holdout=True)["hosts"][h])
            self.assertEqual(
                [counts[k] for k in ("pair", "follow", "calls", "tokens")],
                [reader[k] for k in ("pair", "final", "calls", "tokens")],
            )
            self.assertEqual(reader["changed"], [i for i, _ in diff])
            for edit in ("tokens", "input", "view"):
                changed = copy.deepcopy(data)
                changed["records"]["1-A"]["calls"][0][edit] = "bad"
                with self.assertRaises(AssertionError):
                    verify.check_serial(h, changed)
            data["records"]["1-A"]["calls"].clear()
            with self.assertRaises(AssertionError):
                verify.check_serial(h, data)


class Published(unittest.TestCase):
    def test_independent_recount(self):
        for fresh in (False, True):
            result = report.report(holdout=fresh)
            self.assertTrue(all(v["stable"] for v in result["hosts"].values()))
            with contextlib.redirect_stdout(io.StringIO()):
                verify.verify(result, fresh)
            self.assertEqual(result["decision"] is not None, fresh)
            trial = result["hosts"]["cpu"]["follow"]["pair"]
            trial["calls"] += 1
            with self.assertRaises(AssertionError):
                verify.verify(result, fresh)

    def test_corruption(self):
        here = study.HERE
        table = report.read(here / "pieces.json")
        raw = report.read(here / "gpu.json")
        for key in ("mask_sha256", "input_sha256", "name"):
            broken = copy.deepcopy(raw)
            broken["groups"][0]["trials"][-1][key] = "changed"
            with self.assertRaises(ValueError):
                report.audit("gpu", broken, table)
        with self.assertRaises(ValueError):
            report.audit("gpu", raw, table, True)
        trials = raw["groups"][0]["trials"]
        last = trials[-1]["original"]
        last[0] = (last[0] + 1) % len(raw["answers"])
        self.assertEqual(
            report.base.check_repeats(raw, study.ARMS, blocks=study.BLOCKS),
            [[1, 1, "code-C"]],
        )
        raw["answers"][0]["text"] = "new reply"
        with self.assertRaises(ValueError):
            report.audit("gpu", raw, table)
