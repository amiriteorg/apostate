# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest
from copy import deepcopy
from itertools import permutations

import clauses_report as report
import clauses_study as study


def correct(c):
    return [
        {"text": report.keys(c, n)[i], "limited": False}
        for i in range(4)
        for n in c["values"]
    ]


class TestClauses(unittest.TestCase):
    def setUp(self):
        self.case = study.examples()[0]
        self.row = correct(self.case)

    def test_balance(self):
        cases = study.examples()
        self.assertEqual(len(cases), 24)
        self.assertEqual(
            {tuple(study.kind(c, n) for n in c["values"]) for c in cases},
            set(permutations(("below", "above", "inside", "edge"))),
        )
        for test in (
            lambda c: c["label"] == "A",
            lambda c: c["limits"][0] in c["values"],
        ):
            self.assertEqual(sum(map(test, cases)), 12)
        items = list(report.examples())
        self.assertEqual(len(items), 384)
        for k in ("id", "prompt"):
            self.assertEqual(len({x[k] for x in items}), 384)
        self.assertEqual(
            [x["prompt"] for x in items],
            [x for row in zip(*study.questions(cases)) for x in row],
        )
        self.assertEqual(
            [x["expected"] for x in items],
            [x["text"] for row in zip(*map(correct, cases)) for x in row],
        )

    def test_invalid_claims(self):
        for updates in (
            {"limits": [6, 3]},
            {"label": "C"},
            {"place": "y\nz"},
            {"values": [2, 2, 3, 7]},
            {"limits": [3, True]},
            {"values": [3, 5, 6, 9]},
        ):
            with self.assertRaises(ValueError):
                study.validate([{**self.case, **updates}])

    def test_strict_keys(self):
        for n in (3, 4, 6):
            self.assertEqual(report.keys(self.case, n), ["NO"] * 4)
        self.assertEqual(report.keys(self.case, 2), ["YES", "YES", "YES", "NO"])
        self.assertEqual(report.keys(self.case, 7), ["YES", "YES", "NO", "YES"])
        orig = report.score([self.case], [self.row])
        self.assertEqual(orig["complete"], [1])
        self.assertEqual(len(orig["both"]), 4)
        self.assertEqual(orig["both"], orig["parts"])

    def test_flip_vs_bad_part(self):
        self.row[1]["text"] = "NO"  # 9, upper condition true but listed last
        self.row[2]["text"] = "NO"  # 2, lower condition true but listed first
        self.row[9]["text"] = "YES"  # a wrong part hiding behind correct OR
        out = report.score([self.case], [self.row])
        self.assertEqual(out["flip"], ["1-2", "1-3"])
        self.assertEqual(out["first_only"], ["1-2"])
        self.assertEqual(out["second_only"], ["1-3"])
        self.assertEqual(out["masked"], ["1-2"])
        self.assertEqual(out["missed"], ["1-3"])
        self.assertEqual(len(out["joined"]), 4)

    def test_cutoff(self):
        self.row[0]["text"] = "no"
        self.row[1]["limited"] = True
        self.row[9]["status"] = "failed"
        out = report.score([self.case], [self.row])
        self.assertEqual(out["unscored"], ["1-1", "1-2"])
        self.assertEqual(len(out["invalid"]), 3)
        self.assertEqual(out["flip"], [])
        self.assertNotIn("1-2", out["joined"])
        self.assertFalse(out["complete"])

    def test_decision(self):
        before = deepcopy(self.row)
        before[1]["text"] = "NO"

        def passes():
            d = report.summarize([self.case], [before], second=[self.row])
            return report.passes(
                {
                    **d,
                    "misses": [],
                    "witness": [
                        {"text": t, "limited": False} for t in ("TRUE", "FALSE")
                    ],
                }
            )

        self.assertTrue(passes())
        self.row[9]["text"] = "YES"
        self.assertFalse(passes())


class Published(unittest.TestCase):
    def test_registered_counts(self):
        import clauses
        from research.clauses import verify

        runs = report.load()
        results = report.report(runs)
        self.assertFalse(results["passed"])
        self.assertEqual(verify.truth()["1-2"], ("YES", "YES", "NO", "YES"))
        for h, d in runs.items():
            s, view = clauses.host_data(h, d)
            self.assertEqual(s, results["hosts"][h])
            self.assertFalse(s["misses"])
            self.assertEqual(s["costs"]["original"]["joined"]["calls"], 192)
            self.assertEqual(len(s["original"]["both"]), 44)
            if h == "small":
                self.assertEqual(len(s["original"]["masked"]), 9)
                self.assertEqual(len(s["original"]["parts"]), 63)
                continue
            self.assertEqual(view["app"]["correct"], 96)
            self.assertEqual(view["app"]["parts"], 96)
            self.assertEqual(view["app"]["changed"], 0)
            self.assertEqual(s["changes"]["lower-first"]["lost"], ["23-2"])
            self.assertEqual(len(s["original"]["missed"]), 52)
            self.assertEqual(len(s["edited"]["flip"]), 45)
            self.assertEqual(len(s["edited"]["both"]), 48)
            self.assertFalse(report.passes(s))
            self.assertFalse(s["edited"]["complete"])

    def test_reject_modified_data(self):
        from research.clauses import verify

        pieces = verify.load("pieces")
        raw = verify.load("cpu")
        for path, value in [
            (("groups", 0, "upper-2", 0, 1), 123),
            (("runs", "edited", 1, "width"), 0),
            (("runs", "original", 0, "rows", 0, "text"), "no"),
            (("adapter",), "different"),
        ]:
            d = deepcopy(raw)
            target = d
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.assertRaises(ValueError):
                report.audit("cpu", d, pieces)
        for file, field, value in (
            ("calls", "input", "x"),
            ("results", "answer", "YES"),
        ):
            extra = verify.load("ask-cpu")
            extra[file][0][field] = value
            with self.assertRaises(AssertionError):
                verify.application(raw, extra)

    def test_two_private_runs(self):
        import json
        import tempfile
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path

        import clauses

        rows = [
            {"id": x["id"], "reply": x["expected"], "limited": False}
            for x in report.examples()
        ]
        with tempfile.TemporaryDirectory() as name, redirect_stdout(StringIO()):
            root = Path(name)
            a, b = root / "a", root / "b"
            a.write_text("\n".join(map(json.dumps, reversed(rows))))
            rows[0]["reply"] = "</script><img src=x>"
            rows[1]["limited"] = True
            b.write_text("\n".join(map(json.dumps, rows)))
            out = root / "saved"
            self.assertEqual(
                clauses.main(
                    ["--replies", str(a), "--compare", str(b), "--out", str(out)]
                ),
                0,
            )
            score = json.loads((out / "scores.json").read_bytes())
            self.assertEqual(len(score["original"]["complete"]), 24)
            self.assertEqual(
                score["edited"]["invalid"], ["1-1-lower-first", "2-1-lower-first"]
            )
            self.assertEqual(score["changes"]["both"]["lost"], ["1-1", "2-1"])
            self.assertNotIn("</script><img", (out / "index.html").read_text())
            self.assertIsNone(score["misses"])
            for errors in (
                rows[1:],
                rows + [rows[0]],
                [{**x, "limited": 0} for x in rows],
            ):
                b.write_text("\n".join(map(json.dumps, errors)))
                with self.assertRaises(ValueError):
                    report.imported(b)

    def test_providers(self):
        import json

        import commercial
        import study_cli
        from test_neutral import result

        cases = study.examples()
        for provider in ("openai", "anthropic", "gemini"):
            requests = study_cli.provider_batch(
                study.questions(cases), provider, "demo", 12
            )
            self.assertEqual(len(requests), 384)
            self.assertNotIn('"expected"', commercial.export(requests, provider))
            replies = [
                result(
                    provider, k, item["expected"], item["id"] == "clauses-01-lower-2"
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
                len(study.ARMS),
            )
            scores = report.score(cases, rows)
            self.assertEqual(len(scores["both"]), 96)
            self.assertEqual(scores["invalid"], ["1-2-lower"])
            self.assertEqual(len(scores["joined"]), 95)
            with self.assertRaises(ValueError):
                study_cli.responses(
                    requests,
                    provider,
                    "demo",
                    map(json.dumps, replies[1:]),
                    12,
                    None,
                    len(study.ARMS),
                )
