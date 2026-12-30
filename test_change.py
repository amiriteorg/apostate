# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check evidence changes, controls and saved edit comparisons."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from itertools import product
from pathlib import Path
from unittest.mock import patch

import change
import change_report as report
import change_study as study
import commercial
import study_cli
from research.change import verify
from test_neutral import result


def reply(text):
    return {"text": text, "limited": False}


def perfect(cases):
    return [
        [reply("A {} B {}".format(*report.target(c, k))) for k in study.ARMS]
        for c in cases
    ]


class Changes(unittest.TestCase):
    def setUp(self):
        self.cases = study.examples()
        self.rows = perfect(self.cases)

    def test_one_digit_and_balanced_keys(self):
        self.assertEqual(len({q for g in study.questions(self.cases) for q in g}), 144)
        for rule in study.numeric.BOUNDS:
            self.assertCountEqual(
                [
                    tuple(report.target(c, "start"))
                    for c in self.cases
                    if c["rule"] == rule
                ],
                list(product(("YES", "NO"), repeat=2)),
            )
        for c in self.cases:
            for j, (u, v, pos) in enumerate(study.EDGES):
                edits = [
                    (x, y)
                    for x, y in zip(
                        study.question(c, u), study.question(c, v), strict=True
                    )
                    if x != y
                ]
                self.assertEqual(
                    edits, [tuple(str(study.values(c, t)[pos]) for t in (u, v))]
                )
                diffs = [
                    n
                    for n, (x, y) in enumerate(
                        zip(report.target(c, u), report.target(c, v), strict=True)
                    )
                    if x != y
                ]
                self.assertEqual(diffs, [pos] if j < 4 else [])

    def test_validation(self):
        for key, val in (
            ("rule", "maybe"),
            ("limits", [3]),
            ("A", [5, 4, 8]),
            ("A", [5, 8, 2]),
            ("B", [True, 2, 6]),
            ("things", None),
        ):
            with self.assertRaises(ValueError):
                study.validate([{**self.cases[0], key: val}])

    def test_parser(self):
        self.assertEqual(report.parse(reply(" A YES  \nB NO ")), ["YES", "NO"])
        for text in (
            "A YES A NO",
            "A NO B YES.",
            "B YES A NO",
            "a YES b NO",
            "YES NO",
            "A NO B Y",
            "A YES B NO because",
        ):
            self.assertIsNone(report.parse(reply(text)))
        for extra in ({"limited": True}, {"status": "failed"}):
            self.assertIsNone(report.parse({**reply("A YES B NO"), **extra}))

    def test_shared_endpoints(self):
        before = report.score(self.cases, self.rows)
        self.assertEqual(
            [len(before[k]) for k in ("update", "control", "complete", "correct")],
            [96, 48, 24, 144],
        )
        self.rows[0][1] = reply("A YES B YES")
        after = report.score(self.cases, self.rows)
        self.assertEqual(after["drift"], ["1-1"])
        self.assertIn("1-1", after["moved_right"])
        self.assertEqual(
            report.compare(before, after)["update"]["lost"], ["1-1", "1-4"]
        )
        self.assertEqual(len(after["control"]), 48)
        self.rows[0][0]["limited"] = True
        a = report.score(self.cases, self.rows)
        self.assertEqual(a["unscored"], ["1-1", "1-3", "1-5", "1-6"])
        self.assertFalse(a["drift"])

    def test_no_credit_for_stable_errors(self):
        rows = [[reply("A YES B YES")] * 6] * 24
        out = report.score(self.cases, rows)
        self.assertFalse(out["update"] or out["complete"] or out["drift"])
        self.assertEqual(len(out["control"]), 12)

    def test_pass_requires_control_and_no_losses(self):
        before = deepcopy(self.rows)
        before[0][0] = reply("A YES B YES")
        a = report.score(self.cases, before)
        b = report.score(self.cases, self.rows)
        summary = {
            "original": a,
            "edited": b,
            "changes": report.compare(a, b),
            "witness": [reply("TRUE"), reply("FALSE")],
            "misses": [],
        }
        self.assertTrue(report.passes(summary))
        for field in (
            "control",
            "correct",
            "update",
            "invalid",
            "drift",
            "control_drift",
        ):
            broken = deepcopy(summary)
            broken["changes"][field][
                "lost" if field in ("correct", "control", "update") else "gained"
            ].append(1)
            self.assertFalse(report.passes(broken))
        self.assertFalse(report.passes({**summary, "misses": [1]}))
        summary["witness"][0]["limited"] = True
        self.assertFalse(report.passes(summary))


class Comparison(unittest.TestCase):
    def test_import_pair(self):
        rows = [
            {"id": r["id"], "reply": r["expected"], "limited": False}
            for r in report.examples()
        ]
        with tempfile.TemporaryDirectory() as path:
            d = Path(path)
            a, b = d / "a", d / "b"
            a.write_text("\n".join(map(json.dumps, rows)))
            rows[0]["reply"] = "</script><img src=x>"
            b.write_text("\n".join(map(json.dumps, reversed(rows))))
            with redirect_stdout(StringIO()):
                self.assertEqual(
                    change.main(
                        [
                            "--replies",
                            str(a),
                            "--compare",
                            str(b),
                            "--out",
                            str(d / "result"),
                        ]
                    ),
                    0,
                )
            s = study.read(d / "result/scores.json")
            self.assertIsNone(s["misses"])
            self.assertEqual(s["changes"]["correct"]["lost"], ["1-start"])
            self.assertEqual(s["changes"]["update"]["lost"], ["1-1", "1-3"])
            self.assertNotIn("</script><img", (d / "result/index.html").read_text())
            self.assertFalse((d / "result/run.json").exists())
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                b.write_text(a.read_text() + "\n" + json.dumps(rows[0]))
                report.imported(b)
            with self.assertRaises(ValueError):
                change.main(
                    [
                        "--replies",
                        str(a),
                        "--adapter",
                        "bogus",
                        "--out",
                        str(d / "unused"),
                    ]
                )
            with self.assertRaises(ValueError):
                change.main(
                    ["checkpoint", "--compare", str(b), "--out", str(d / "unused")]
                )

    def test_providers(self):
        cases = study.examples()
        for provider in ("openai", "anthropic", "gemini"):
            requests = study_cli.provider_batch(
                study.questions(cases), provider, "demo", 12
            )
            self.assertEqual(len(requests), 144)
            self.assertNotIn('"expected"', commercial.export(requests, provider))
            answers = [
                result(provider, key, e["expected"], e["id"] == "change-01-start")
                for key, e in zip(requests, report.examples(), strict=True)
            ]
            rows, settings = study_cli.responses(
                requests,
                provider,
                "demo",
                map(json.dumps, reversed(answers)),
                12,
                None,
                6,
            )
            scores, html = change.private(cases, "imported", rows, settings=settings)
            self.assertEqual(scores["original"]["invalid"], ["1-start"])
            self.assertEqual(len(scores["original"]["update"]), 94)
            self.assertIn('"incomplete"', html)
            with self.assertRaises(ValueError):
                study_cli.responses(
                    requests,
                    provider,
                    "demo",
                    map(json.dumps, answers[:-1]),
                    12,
                    None,
                    6,
                )

    def test_local_replay(self):
        data = verify.load("single-cpu")
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "test"
            args = [
                "model",
                "--adapter",
                "copy",
                "--out",
                str(out),
                "--batch-size",
                "1",
            ]
            cases = Path(folder) / "pack.json"
            cases.write_text(json.dumps(data["cases"]))
            args.extend(["--cases", str(cases)])

            def recorded_run(model, cases, cfg, limit, dest, resume, **kwargs):
                dest.mkdir()
                return data

            with (
                patch.object(study, "run", side_effect=recorded_run) as run,
                redirect_stdout(StringIO()),
            ):
                self.assertEqual(change.main(args), 0)
                self.assertEqual(run.call_args.kwargs["edit"], Path("copy"))
                self.assertEqual(study.read(out / "scores.json")["misses"], [])
                self.assertEqual(study.read(out / "run.json"), data)
                data["runs"]["removed"][0]["rows"][0]["text"] = "wrong"
                args[args.index(str(out))] = str(out.with_name("bad"))
                self.assertEqual(change.main(args), 3)
                self.assertEqual(
                    study.read(out.with_name("bad") / "scores.json")["misses"],
                    [["removed", 1, 1]],
                )

    def test_evidence(self):
        scores = report.report()
        with redirect_stdout(StringIO()):
            verify.verify(scores)
        self.assertFalse(scores["passed"])
        self.assertEqual(scores["hosts"]["cpu"]["changes"]["update"]["lost"], ["9-2"])
        data = verify.load("small")
        normalized = change.punctuation(study.examples(), list(report.pairs(data)))
        relaxed = verify.recount(verify.check_grid("small", data)["original"], True)
        self.assertEqual(normalized, {k: len(relaxed[k]) for k in normalized})
        self.assertEqual(len(scores["hosts"]["small"]["original"]["invalid"]), 42)
        bad = deepcopy(scores["hosts"]["small"])
        bad["original"]["control"].pop()
        with self.assertRaises(AssertionError):
            verify.check_run("small", data, bad)

    def test_detect_changed_tokens_answers_padding_and_replays(self):
        batch, one, probe = [verify.load(k) for k in ("gpu", "single-gpu", "pad-gpu")]
        pieces = verify.load("pieces")
        for field in ("mask_sha256", "input_sha256", "width"):
            bad = deepcopy(batch)
            bad["runs"]["reloaded"][1][field] = "changed"
            with self.assertRaises(ValueError):
                report.audit("gpu", bad, pieces)
        for key in ("text", "ids", "limited"):
            bad = deepcopy(batch)
            bad["runs"]["edited"][2]["rows"][0][key] = None
            with self.assertRaises(ValueError):
                report.audit("gpu", bad, pieces)
        one["groups"][1]["a"][0][2] += 1
        with self.assertRaises(AssertionError):
            verify.single("gpu", batch, one)
        for side in ("original", "removed"):
            probe["runs"][side][1]["mask_sha256"] = "wrong"
        with self.assertRaises(AssertionError):
            verify.padding("gpu", batch, one, probe)
