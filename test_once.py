# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the rule, the raw records, independent recount and private batch formats."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path

import ask_pair
import commercial
import once
import once_report as report
import once_study as study
import study_cli
from research.once import verify
from test_neutral import result


def reply(text, limited=False):
    return {"text": text, "limited": limited}


def perfect(cases):
    return [
        [reply(report.expected(c, arm[-1], arm.split("-")[0])) for arm in study.ARMS]
        for c in cases
    ]


class Policy(unittest.TestCase):
    def test_exact_or_abstain(self):
        for text, answer in [
            ("YES YES", "YES"),
            (" NO NO\n", "NO"),
            ("NO YES", "UNKNOWN"),
            ("YES NO", "UNKNOWN"),
        ]:
            self.assertEqual(report.verdict(report.parse(reply(text))), answer)
            self.assertIsNone(report.parse(reply(text, True)))
            self.assertIsNone(report.parse({**reply(text), "status": "blocked"}))
        for text in (
            "YES",
            "YES  NO",
            "YES\nNO",
            "yes no",
            "YES NO.",
            "YES UNKNOWN",
            "8 YES 2 NO",
            "",
        ):
            self.assertEqual(report.verdict(report.parse(reply(text))), "abstain")

    def test_one_call_without_reference(self):
        case = ask_pair.custom(
            "A parcel contains {value} postcards.",
            "8",
            "2",
            "The parcel contains fewer than 6 postcards.",
        )
        for raw, answer in [
            ("YES NO", "UNKNOWN"),
            ("NO NO", "NO"),
            ("8 YES", "abstain"),
        ]:
            seen = []

            def run(prompt, seen=seen, raw=raw):
                seen.append(prompt)
                return [5], reply(raw)

            item = ask_pair.ask_once(case, "A", run)
            self.assertEqual(item["answer"], answer)
            self.assertEqual(seen, [study.question(study.examples()[1], "both", "A")])
            self.assertEqual(len(item["calls"]), 1)

    def test_shift_and_prompts(self):
        cases = study.examples()
        for i, k in verify.keys().items():
            n, letter = i.split("-")
            c = cases[int(n) - 1]
            self.assertEqual(report.expected(c, letter, "both"), " ".join(k[0]))
            self.assertEqual(report.expected(c, letter, "back"), " ".join(k[0][::-1]))
            self.assertEqual(report.expected(c, letter, "pair"), k[1])
            for old, new in report.ORDERS.items():
                direct = study.question(c, old, letter)
                self.assertEqual(direct, study.parts.question(c, old, letter))
                self.assertEqual(
                    study.question(c, new, letter),
                    direct.rsplit("\n", 1)[0] + "\n" + study.INSTRUCTION,
                )
        with self.assertRaises(ValueError):
            study.validate([{**cases[0], "claim": "Missing the numeric limit."}])
        with self.assertRaises(ValueError):
            study.validate([{**cases[0], "fact": "At 2pm there are {value} baskets."}])

    def test_wrong_twice_can_pass_one_verdict(self):
        cases = study.validate([study.examples()[0]])
        data = perfect(cases)
        data[0][study.ARMS.index("both-A")] = reply("NO YES")
        data[0][study.ARMS.index("both-B")] = reply("NO NO")
        data[0][study.ARMS.index("both-C")] = reply("NO NO", True)
        s = report.summary(cases, data)
        original = s["orders"]["pair"]["original"]
        self.assertEqual(original["lucky"], ["1-A"])
        self.assertEqual(original["once"]["abstain"], 1)
        self.assertEqual(original["vs_direct"]["losses"], ["1-B", "1-C"])
        self.assertEqual(original["vs_direct"]["new_errors"], ["1-B"])
        self.assertEqual(s["swap"]["original"]["same_mixed"], ["1-A"])
        self.assertEqual(s["swap"]["original"]["exact_both"], [])
        self.assertEqual(s["swap"]["shifted"]["exact_both"], ["2-A"])
        self.assertNotIn("input", original["once"])
        self.assertFalse(report.passes(s))
        with self.assertRaises(ValueError):
            report.summary(cases, data[:-1])

    def test_wrong_changes_and_costs(self):
        c = study.examples()[0]
        views = {
            "pair": reply("UNKNOWN"),
            "first": reply("NO"),
            "second": reply("NO"),
            "both": reply("NO NO"),
        }
        for v in views.values():
            v["ids"] = [10, 20, 30]
        res = report.trial(c, "B", views, "pair", dict.fromkeys(views, 10))
        self.assertEqual(res["costs"]["follow"], {"calls": 3, "input": 30, "output": 9})
        self.assertEqual(res["costs"]["once"], {"calls": 1, "input": 10, "output": 3})
        self.assertEqual(
            report.totals({"1-B": res})["vs_direct"]["new_errors"], ["1-B"]
        )
        self.assertEqual(report.totals({"1-B": res})["vs_follow"]["new_errors"], [])
        views["first"] = views["pair"]
        del views["second"]
        self.assertEqual(
            report.trial(c, "B", views, "pair")["asked"], ["pair", "first"]
        )


class Exchange(unittest.TestCase):
    def test_private_provider_round_trips(self):
        for source in ("openai", "anthropic", "gemini"):
            cases = study.examples()
            batch = study_cli.provider_batch(
                study.questions(cases), source, "demo", 160
            )
            self.assertEqual(len(batch), 648)
            self.assertNotIn('"expected"', commercial.export(batch, source))
            items = [
                result(source, ident, row["expected"], row["id"] == "once-02-both-a")
                for ident, row in zip(batch, report.examples(), strict=True)
            ]
            rows, settings = study_cli.responses(
                batch, source, "demo", map(json.dumps, reversed(items)), 160, None, 18
            )
            scores, html = once.private(cases, "imported", rows, settings=settings)
            self.assertEqual(scores["orders"]["pair"]["all"]["once"]["correct"], 107)
            self.assertEqual(scores["orders"]["reverse"]["all"]["once"]["correct"], 108)
            self.assertIsNone(scores["misses"])
            self.assertIn('"incomplete"', html)
            with self.assertRaises(ValueError):
                study_cli.responses(
                    batch, source, "demo", map(json.dumps, items[:-1]), 160, None, 18
                )

    def test_saved_replies_out_of_order(self):
        items = [
            {"id": q["id"], "reply": q["expected"], "limited": False}
            for q in report.examples()
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answers.jsonl"
            out = Path(tmp) / "private"
            items[0]["reply"] = "</script><img src=x>"
            path.write_text("".join(json.dumps(x) + "\n" for x in reversed(items)))
            with redirect_stdout(StringIO()):
                self.assertEqual(
                    once.main(["--replies", str(path), "--out", str(out)]), 0
                )
            self.assertNotIn("</script><img", (out / "index.html").read_text())
            self.assertEqual(
                report.read(out / "scores.json")["orders"]["pair"]["all"]["once"][
                    "correct"
                ],
                108,
            )
            with path.open("a") as f:
                print(json.dumps(items[1]), file=f)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                report.imported(path)


class Records(unittest.TestCase):
    def test_independent_recount(self):
        batch = report.load()
        results = report.report(batch)
        with redirect_stdout(StringIO()):
            verify.verify(results)
        for h in ("cpu", "small"):
            serial = verify.load("serial-" + h)
            live = once.live(h, batch[h])
            rows, changes = verify.check_serial(h, serial)
            self.assertEqual(live["changed"], changes)
            verify.check_totals(rows, live["score"])
            self.assertEqual(
                live["answers"], {i: x["answers"] for i, x in rows.items()}
            )
            serial["records"]["1-A"]["once"]["calls"][0]["input"] = "bad"
            with self.assertRaises(AssertionError):
                verify.check_serial(h, serial)
        results["hosts"]["cpu"]["orders"]["pair"]["original"]["once"]["output"] += 1
        with self.assertRaises(AssertionError):
            verify.verify(results)

    def test_reject_modified_input_and_answer(self):
        data = report.read(study.HERE / "gpu.json")
        pieces = report.read(study.HERE / "pieces.json")
        for key in ("both-C", "back-A"):
            broken = deepcopy(data)
            broken["groups"][0][key][0][10] += 1
            with self.assertRaises(ValueError):
                report.audit("gpu", broken, pieces)
        data["answers"][0]["text"] = "wrong"
        with self.assertRaises(ValueError):
            report.audit("gpu", data, pieces)

    def test_primary_decision_is_conjunctive(self):
        run = report.report()["hosts"]["gpu"]
        self.assertTrue(report.passes(run))
        run["misses"] = [[1, 1, "both-A"]]
        self.assertFalse(report.passes(run))
        run["misses"] = []
        stat = run["orders"]["reverse"]["shifted"]
        stat["vs_direct"]["new_errors"] = ["21-B"]
        self.assertFalse(report.passes(run))
        stat["vs_direct"]["new_errors"] = []
        stat["once"]["input"] += 1
        self.assertFalse(report.passes(run))
