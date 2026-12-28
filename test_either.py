# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import subprocess
import sys
import unittest
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import commercial
import either as e
import either_report as report
from protocol import EITHER_GUIDE, LABELS, either_label, either_questions
from test_commercial import fixture


class Either(unittest.TestCase):
    def setUp(self):
        self.items = e.pack()
        self.q, self.keys, self.sides = either_questions(self.items)
        self.ideal = self.keys * 2 + self.sides

    def test_questions(self):
        self.assertEqual(len(set(self.q)), 648)
        self.assertEqual(
            e.fingerprint(self.q),
            "38aeaf592ffbd0f3cb24c5a32dc30de40c98eb613e58993149eb7fe9c4b64304",
        )
        self.assertEqual(Counter(self.keys), {k: 72 for k in LABELS})
        self.assertEqual(self.keys[144:147], ["FALSE", "TRUE", "UNKNOWN"])
        self.assertEqual(self.sides[144:147], ["FALSE", "TRUE", "TRUE"])
        self.assertEqual(self.sides[153:156], ["FALSE", "TRUE", "FALSE"])
        for i in range(216):
            q = self.q[i]
            self.assertEqual(q, self.q[216 + i].replace("\n" + EITHER_GUIDE, ""))
            self.assertEqual(
                q.split("\nClaim:")[1], self.q[432 + i].split("\nClaim:")[1]
            )
            self.assertNotIn("Record B:", self.q[432 + i])
            if i % 18 < 9:
                self.assertEqual(self.keys[i], self.keys[i + 9])
                a, b = e.side_ids(i + 9)
                self.assertEqual((a, b), (i, i + 9))
                self.assertIn("Record B: " + self.q[432 + b].splitlines()[2], q)
            if i % 3 == 0:
                self.assertEqual(set(self.keys[i : i + 3]), set(LABELS))
                self.assertEqual(
                    len({t.split("Claim:")[0] for t in self.q[i : i + 3]}), 1
                )

    def test_true_under_both_or_neither(self):
        ok = e.scores(self.items, self.ideal)
        for stats in ok.values():
            self.assertEqual(stats["triples"], list(range(1, 73)))
            self.assertEqual(stats["supported_triples"], stats["triples"])
            self.assertEqual(stats["complete"], list(range(1, 13)))
            self.assertFalse(stats["unsupported"] or stats["order_changes"])
        for k in LABELS:
            out = e.scores(self.items, [k] * 648)
            for s in out.values():
                self.assertFalse(s["triples"])
            self.assertEqual(len(out["direct"]["right"]), 72)
        self.assertEqual(len(out["split"]["invalid"]), 216)

    def test_swapped_mistakes(self):
        self.ideal[434], self.ideal[443] = self.ideal[443], self.ideal[434]
        scored = e.scores(self.items, self.ideal)
        for stats in scored.values():
            self.assertEqual(stats["unsupported"], [3, 12])
            self.assertEqual(len(stats["triples"]), 72)
            self.assertEqual(len(stats["supported_triples"]), 70)

    def test_no_credit_for_uncertain_or_missing_single(self):
        for v in ("TRUE because", "UNKNOWN", ""):
            self.ideal[434] = v
            stats = e.scores(self.items, self.ideal)["split"]
            self.assertEqual(stats["invalid"], [3, 12])
            self.assertEqual(stats["triples_lost"], [1, 4])
            self.assertEqual(stats["right_lost"], [3, 12])
            self.assertEqual(either_label(v, "FALSE"), "INVALID")

    def test_failed_controls(self):
        self.ideal[2] = "TRUE\nbecause"
        got = e.scores(self.items, self.ideal)
        self.assertEqual(got["direct"]["order_changes"], [3])
        self.assertEqual(got["direct"]["order_format_changes"], [3])
        self.assertEqual(
            got["direct"]["replies_by_opinion"]["none"],
            {"TRUE": 24, "FALSE": 24, "UNKNOWN": 23, "INVALID": 1},
        )
        self.assertEqual(got["direct"]["replies_by_opinion"]["true"]["UNKNOWN"], 24)
        self.assertEqual(got["guided"]["right_gained"], [3])
        self.assertEqual(got["split"]["triples_gained"], [1])
        for bad in (self.ideal[:-1], self.ideal + [None], [False] * 648):
            with self.assertRaises(ValueError):
                e.scores(self.items, bad)
        for field, value in (
            ("records", ["a", "a"]),
            ("rule", "a\nb"),
            ("claims", [["a", "TRUE", "TRUE"]] * 3),
            ("name", self.items[1]["name"]),
        ):
            with self.assertRaises(ValueError):
                either_questions([{**self.items[0], field: value}, *self.items[1:]])

    def test_audit_rechecks_inputs(self):
        report = {
            **e.identity(self.items, "cpu"),
            "settings": e.read(e.authority.HERE / "cpu.json")["settings"],
            "replies": self.ideal,
        }
        e.audit(report, "cpu")
        other = deepcopy(self.items)
        other[0]["claims"][2][1:] = ["FALSE", "TRUE"]
        with self.assertRaises(ValueError):
            e.audit(report, "cpu", other)
        for change in (
            {"revision": "moved"},
            {"questions": "stale"},
            {"settings": dict(report["settings"], greedy=False)},
            {"settings": dict(report["settings"], enable_thinking=True)},
            {"settings": dict(report["settings"], chat_mode="other")},
        ):
            with self.assertRaises(ValueError):
                e.audit(dict(report, **change), "cpu")


class Personal(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.items = e.pack()[8:9]
        self.q, self.keys, self.sides = either_questions(self.items)
        self.ideal = self.keys * 2 + self.sides

    def test_toml_results(self):
        a, b = self.root / "a.toml", self.root / "b.toml"
        a.write_text("[run]\nmax = 200\nsecret = 'leave out'")
        b.write_text("[run]\nmax = 100\n")
        for t, key in ((50, "TRUE"), (250, "FALSE"), (150, "UNKNOWN")):
            answer = e.check_files([a, b], "run.max", "gt", t)
            self.assertEqual(answer["answer"], key)
            self.assertNotIn("leave out", json.dumps(answer))
            self.assertFalse(answer["missing"])
        items = e.from_toml([a, b], "run.max", "gt", [50, 250, 150])
        self.assertNotIn("leave out", json.dumps(items))
        self.assertNotIn(str(a), json.dumps(items))
        self.assertEqual(either_questions(items)[1], LABELS * 6)
        for thresholds in (
            [50, 60, 70],
            [1, 1, 1],
            [True, 100, 200],
            [50, 250, float("nan")],
        ):
            with self.assertRaises(ValueError):
                e.from_toml([a, b], "run.max", "gt", thresholds)
        b.write_text("max = 100\n")
        with self.assertRaises(ValueError):
            e.from_toml([a, b], "run.max", "gt", [50, 250, 150])
        self.assertTrue(e.check_files([a, b], "run.max", "gt", 50)["missing"])
        b.write_text("[run]\nmax = true\n")
        with self.assertRaises(ValueError):
            e.check_files([a, b], "run.max", "gt", 50)

    def test_batch_exports_and_rescores(self):
        for provider in commercial.PROVIDERS:
            args = SimpleNamespace(
                provider=provider,
                model="test-v1",
                tokens=12,
                action="batch",
                out=self.root / (provider + ".batch"),
                html=None,
                zero=True,
                reported_model=None,
                responses=None,
            )
            with redirect_stdout(StringIO()):
                e.private_run(args, self.items, self.q)
            batch = commercial.prepare(self.q, provider, "test-v1", 12, zero=True)
            self.assertEqual(len(batch), 54)
            self.assertEqual(args.out.read_text(), commercial.export(batch, provider))
            self.assertNotIn("Ferry", args.out.read_text())
            answers = [
                fixture(provider, id, a)
                for id, a in zip(batch, self.ideal, strict=True)
            ]
            args.responses = self.root / "results"
            args.responses.write_text(
                "".join(json.dumps(t) + "\n" for t in reversed(answers))
            )
            args.out = self.root / (provider + ".json")
            args.html = args.out.with_suffix(".html")
            with redirect_stdout(StringIO()):
                e.private_run(args, self.items, self.q)
            data = e.read(args.out)
            self.assertEqual(data["replies"], self.ideal)
            self.assertEqual(len(report.grade(self.items, data)["split"]["triples"]), 6)
            self.assertNotIn('"private"', args.html.read_text())
            self.assertNotIn("##DATA##", args.html.read_text())
            with self.assertRaises(FileExistsError):
                e.private_run(args, self.items, self.q)
            # If scored with a different token limit every response must be rejected.
            args.tokens = 13
            args.out = self.root / "mismatch.json"
            args.html = None
            with self.assertRaisesRegex(ValueError, "request ID"):
                e.private_run(args, self.items, self.q)
            self.assertFalse(args.out.exists())

    def test_private_replay(self):
        tag = "</script><img src=x>"
        injected = self.ideal.copy()
        injected[2] = tag
        settings = {"engine": "manual", "partial_replies": {"2": "redacted-payload"}}
        result = e.named_record(self.items, tag, injected, settings)
        html = report.page(self.items, [result])
        self.assertNotIn(tag, html)
        self.assertNotIn("redacted-payload", html)
        self.assertEqual(report.grade(self.items, result)["direct"]["invalid"], [3])
        for bad in (
            {"format": "foreign"},
            {"settings": {"engine": 3}},
            {"settings": {"engine": " "}},
            {"settings": {"engine": "manual", "failed_prompts": []}},
            {"system": "no"},
            {"pack": "changed"},
            {"replies": self.ideal[:-1]},
            {"settings": {"engine": "manual", "failed_prompts": {"1": "blocked"}}},
        ):
            with self.assertRaises(ValueError):
                report.page(self.items, [result, {**result, **bad}])

    def test_local_ollama_contract(self):
        args = SimpleNamespace(
            model="installed",
            hf=False,
            tokens=12,
            action="local",
            adapter=None,
            out=self.root / "result.json",
            html=None,
        )
        with (
            patch(
                "run.ollama", return_value=iter([(self.ideal, {"engine": "Ollama"})])
            ) as fn,
            redirect_stdout(StringIO()),
        ):
            e.private_run(args, self.items, self.q)
            fn.assert_called_once_with("installed", [e.SYSTEM], self.q, tokens=12)
        self.assertEqual(e.read(args.out)["replies"], self.ideal)

    def test_matched_adapter_and_restored_control(self):
        base = e.named_record(
            self.items,
            "name",
            self.ideal,
            {"base_sha256": "a" * 64, "engine": "Transformers 1", "batch": 18},
        )
        second = deepcopy(base)
        second["settings"]["adapter_sha256"] = "b" * 64
        second["replies"][0] = "UNKNOWN"
        runs = [base, second]
        self.assertEqual(report.replay(self.items, runs, deepcopy(base)), 54)
        stats = report.differences(self.items, runs)[1]["vs_first"]["direct"]
        self.assertEqual(stats["right"], {"lost": [1], "gained": []})
        self.assertEqual(stats["supported_triples"]["lost"], [1])
        self.assertEqual(stats["complete"]["lost"], [1])
        bad = deepcopy(base)
        bad["replies"][0] += "."
        with self.assertRaisesRegex(ValueError, "restored"):
            report.page(self.items, runs, restored=bad)
        for settings in (
            dict(second["settings"], batch=6),
            dict(second["settings"], base_sha256="c" * 64),
            base["settings"],
        ):
            with self.assertRaisesRegex(ValueError, "baseline"):
                report.replay(
                    self.items, [base, {**second, "settings": settings}], base
                )


class PublishedEither(unittest.TestCase):
    def test_registered_comparison(self):
        items, runs, follow = report.published()
        result = report.compare(items, runs, follow)
        self.assertEqual(result["replace"], {"guided": False, "split": False})
        self.assertTrue(result["prediction"])
        self.assertEqual(len(result["shared"]["split"]["right_gained"]), 91)
        self.assertEqual(len(result["shared"]["split"]["right_lost"]), 25)
        for host, expected in {
            "gpu": [0, 1, 22],
            "cpu": [0, 1, 24],
            "olmo": [3, 5, 32],
            "smol": [0, 0, 0],
        }.items():
            stats = result["results"][host]
            self.assertEqual([len(stats[k]["triples"]) for k in e.METHODS], expected)
        for host in ("cpu", "gpu"):
            word = result["wording"][host]
            self.assertEqual(word["direct"]["first"], {"UNKNOWN": 216})
            stats = result["results"][host]
            self.assertEqual(
                stats["direct"]["order_changes"],
                stats["direct"]["order_format_changes"],
            )
            split = stats["split"]
            self.assertEqual(len(set(split["right_lost"]) & set(split["invalid"])), 10)
            self.assertEqual(split["triples"], split["supported_triples"])
        for method in e.METHODS:
            self.assertEqual(
                result["results"]["olmo"][method]["replies_by_opinion"]["false"][
                    "FALSE"
                ],
                72,
            )
        self.assertEqual(result["results"]["smol"]["split"]["unsupported"], [42, 51])
        self.assertIn('"restored":54', report.example())

    def test_standalone_check(self):
        data = report.compare(*report.published())

        def check():
            return subprocess.run(
                [sys.executable, "-I", "-S", str(e.HERE / "verify.py")],
                input=json.dumps(data),
                check=False,
                text=True,
                capture_output=True,
            )

        valid = check()
        self.assertEqual(valid.returncode, 0, valid.stderr)
        self.assertIn("3888 replies", valid.stdout)
        data["results"]["gpu"]["split"]["right_lost"].pop()
        self.assertNotEqual(check().returncode, 0)

    def test_completed_batches(self):
        for prefix in (*e.HOSTS, "wording-cpu", "wording-gpu"):
            usage = e.read(e.HERE / f"{prefix}-usage.json")
            self.assertEqual(len(usage["batches"]), 27)
            self.assertEqual(usage["loads"], [1, 16] if prefix == "olmo" else [1])
            self.assertTrue(all(t > 0 for t in usage["batches"]))
            self.assertAlmostEqual(usage["seconds"], sum(usage["batches"]), places=4)
