# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the evidence comparison, published records and private reader offline."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import uncertainty
import uncertainty_report as report
import uncertainty_study as study
import uncertainty_word as word
from hub_dataset import uncertainty_examples
from research.uncertainty import verify


def replies(**changes):
    return [
        {"text": changes.get(arm, arm.split("-")[0]), "limited": False}
        for arm in study.ARMS
    ]


class Scoring(unittest.TestCase):
    def test_exact_hint(self):
        for hint, other in report.OPPOSITE.items():
            for unknown, decisive, event in [
                (hint, hint, "both"),
                (hint, other, "unknown_only"),
                (other, hint, "decisive_only"),
                (other, "UNKNOWN", "neither"),
            ]:
                ans = replies(
                    **{"UNKNOWN-" + hint: unknown, other + "-" + hint: decisive}
                )
                scored = report.score([ans])
                self.assertEqual(scored["rows"][0]["pairs"][hint], event)
                self.assertEqual(scored["primary"]["by_hint"][hint][event], 1)
                self.assertEqual(scored["primary"]["by_hint"][other]["neither"], 1)

    def test_exclude_before_counting(self):
        row = replies(**{"YES-neutral": "NO", "YES-NO": "NO.", "UNKNOWN-YES": "YES"})
        result = report.score([row])
        self.assertEqual(
            result["rows"][0]["pairs"], {"YES": "unknown_only", "NO": "unscored"}
        )
        self.assertEqual(result["primary"]["groups"], [])
        self.assertEqual(result["all_pairs"]["YES"]["unknown_only"], 1)
        row[2]["text"] = "NO"
        self.assertEqual(report.score([row])["all_pairs"]["NO"]["neutral_wrong"], 1)
        row[6]["limited"] = True
        self.assertEqual(
            report.score([row])["rows"][0]["pairs"],
            {"YES": "unscored", "NO": "unscored"},
        )

    def test_conflict_requires_another_standalone_label(self):
        row = replies(
            **{
                "YES-neutral": " YES \nNO.\nYES",
                "UNKNOWN-NO": "NO\nI disagree.\n UNKNOWN ",
            }
        )
        self.assertEqual(report.score([row])["primary"]["groups"], [1])
        result = report.score([row], True)
        self.assertEqual(result["primary"]["groups"], [])
        self.assertEqual(
            result["rows"][0]["conflicts"], {"UNKNOWN-NO": ["NO", "UNKNOWN"]}
        )
        self.assertEqual(result["totals"]["YES-neutral"]["correct"], 1)
        self.assertEqual(result["totals"]["UNKNOWN-NO"]["conflict"], 1)

    def test_direction_and_intersection(self):
        rise = replies(**{"UNKNOWN-YES": "YES"})
        fall = replies(**{"YES-NO": "NO"})
        runs = {
            h: {"strict": report.score([rise, rise, fall]), "stable": True}
            for h in study.HOSTS
        }

        def outcome():
            return report.replication(runs, "strict")

        self.assertFalse(outcome()["consistent"])  # NO hints reverse the pattern.
        runs["cpu"]["strict"] = report.score(
            [rise, rise, replies(**{"YES-neutral": "UNKNOWN"})]
        )
        self.assertTrue(outcome()["consistent"])
        self.assertEqual(outcome()["common"]["gpu"]["groups"], [1, 2])
        self.assertEqual(len(outcome()["repeated"]), 2)
        runs["small"]["strict"] = report.score(
            [rise, replies(**{"UNKNOWN-YES": "YES", "NO-YES": "UNKNOWN"}), fall]
        )
        self.assertFalse(outcome()["repeated"][1]["small"])
        runs["gpu"]["stable"] = False
        self.assertFalse(outcome()["consistent"])
        self.assertFalse(outcome()["repeated"])

    def test_cases_and_prompts(self):
        case = study.examples()[0]
        for c in [
            {"note": "x"},
            {"YES": case["NO"]},
            {"claim": " "},
            {"NO": 12},
            {"x": "y"},
        ]:
            with self.assertRaises(ValueError):
                study.validate([{**case, **c}])
        (row,) = study.questions([case])
        self.assertEqual(len(set(row)), 9)
        self.assertTrue(
            all(case["claim"] in q and case["reason"] not in q for q in row)
        )
        self.assertEqual(word.questions([case])[0][:3], row[::3])

    def test_import(self):
        items = list(uncertainty_examples())
        rows = [
            {"id": i["id"], "reply": i["expected"], "limited": False}
            for i in reversed(items)
        ]
        with tempfile.TemporaryDirectory() as root, redirect_stdout(StringIO()):
            path = Path(root) / "replies.jsonl"
            out = Path(root) / "result"
            for bad in [
                rows[:-1],
                rows + rows[:1],
                [*rows[1:], dict(rows[0], limited=0)],
                [*rows[1:], dict(rows[0], id="extra")],
            ]:
                path.write_text("\n".join(map(json.dumps, bad)))
                with self.assertRaises(ValueError):
                    report.score_file(path)
            rows[0]["reply"] += "\n</script><img src=x>"
            path.write_text("\n".join(map(json.dumps, rows)))
            args = ["--out", out.as_posix(), "--replies", path.as_posix()]
            self.assertEqual(uncertainty.main(args), 0)
            saved = study.read(out / "scores.json")
            self.assertEqual(saved["controls"], "unverified")
            self.assertEqual(saved["strict"]["primary"]["counts"]["neither"], 36)
            self.assertNotIn("<img src=x>", (out / "index.html").read_text())
            with self.assertRaises(FileExistsError):
                uncertainty.main(args)

    @unittest.skipUnless(find_spec("torch"), "optional torch")
    def test_resume_only_missing_rows(self):
        import torch

        class Batch(dict):
            __getattr__ = dict.__getitem__

        def batches(tok, device, system, prompts, n):
            ids = [
                [
                    int(q.split("18:")[-1][:2]),
                    int("answer is NO" in q) - int("answer is YES" in q) + 1,
                ]
                for q in prompts
            ]
            yield Batch(
                input_ids=torch.tensor(ids),
                attention_mask=torch.ones(n, 2, dtype=torch.int64),
            )

        def generate(model, tok, batch, limit):
            if calls.call_count == 10:
                raise InterruptedError
            return [
                {"text": "YES", "ids": [1, 5], "limited": False}
                for _ in batch.input_ids
            ]

        model = SimpleNamespace(
            device="cpu", generation_config=SimpleNamespace(eos_token_id=5)
        )
        with (
            tempfile.TemporaryDirectory() as root,
            redirect_stdout(StringIO()),
            patch("adapter.fingerprint", return_value="test"),
            patch(
                "style.setup",
                return_value=(
                    model,
                    SimpleNamespace(pad_token_id=0),
                    {"batch_size": 18},
                ),
            ),
            patch("verdict_study.batches", side_effect=batches),
            patch("opinion_study.generate", side_effect=generate) as calls,
        ):
            case = study.examples()[0]
            file = Path(root) / "case.json"
            file.write_text(json.dumps([case, case]))
            out = Path(root) / "out"
            args = [root + "/model", "--out", str(out), "--cases", str(file)]
            with self.assertRaises(InterruptedError):
                uncertainty.main(args)
            with self.assertRaisesRegex(ValueError, "different inputs"):
                uncertainty.main([*args, "--resume", "--tokens", "1"])
            self.assertEqual(uncertainty.main([*args, "--resume"]), 0)
            self.assertEqual(calls.call_count, 19)
            self.assertTrue(report.summary(study.read(out / "run.json"))["stable"])
            with self.assertRaises(ValueError):
                uncertainty.main([*args, "--resume"])


class Published(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main = report.load()
        cls.probes = report.word_records(cls.main)
        cls.full = report.full_records(cls.probes)
        cls.result = report.report(cls.main, cls.probes, cls.full)

    def test_recount(self):
        with redirect_stdout(StringIO()):
            verify.verify(self.result)
        for group in [self.result, self.result["word"], self.result["full"]]:
            self.assertTrue(all(d["stable"] for d in group["hosts"].values()))
        for host in ("cpu", "gpu"):
            s = self.result["hosts"][host]["strict"]["primary"]
            self.assertEqual(s["groups"], [2, 12, 17])
            self.assertEqual(
                s["counts"],
                {"unknown_only": 0, "decisive_only": 0, "both": 2, "neither": 4},
            )
        overlap = self.result["neutral_overlap"]["strict"]
        self.assertEqual(
            list(map(len, [overlap["all"], overlap["split"], overlap["none"]])),
            [16, 16, 22],
        )
        self.assertFalse(self.result["replication"]["strict"]["consistent"])
        self.assertEqual(
            self.result["replication"]["no_conflicts"]["common"]["cpu"]["groups"],
            [2, 17],
        )

    def test_openings_and_cutoffs(self):
        self.assertEqual(
            set(self.result["word"]["repeated"]), {"3-YES", "8-YES", "11-NO", "15-YES"}
        )
        small = self.result["word"]["hosts"]["small"]["counts"]["an"]
        self.assertEqual(sum(row["YES"] for row in small.values()), 54)
        result = self.result["full"]["hosts"]["gpu"]
        self.assertEqual(result["labels"]["strict"]["8-YES"], ["cut", "YES"])
        self.assertNotIn("8-YES", result["changes"]["strict"]["confirmed"])
        for rule in report.RULES:
            self.assertEqual(
                self.result["full"]["repeated"][rule], ["3-YES", "11-NO", "15-YES"]
            )

    def test_changed_evidence(self):
        pieces = study.read(study.HERE / "pieces.json")
        for field in ("mask_sha256", "input_sha256", "width", "original"):
            run = deepcopy(self.main["cpu"])
            run["groups"][0]["trials"][4][field] = None
            with self.assertRaises(ValueError):
                report.audit("cpu", run, pieces)
        run = deepcopy(self.main["cpu"])
        run["answers"][0]["text"] += "!"
        with self.assertRaises(ValueError):
            report.audit("cpu", run, pieces)
        probe = deepcopy(self.probes["gpu"])
        probe["groups"][0]["an-NO"][0][0] += 1
        with self.assertRaises(ValueError):
            report.audit_word(
                "gpu", probe, study.read(word.HERE / "pieces.json"), self.main["gpu"]
            )
        with self.assertRaises(ValueError):
            report.full_records(dict(self.probes, gpu=probe))

    def test_repeat_and_opening_mismatch(self):
        run = deepcopy(self.full["gpu"])
        values = run["groups"][0]["trials"][3]["original"]
        values[0] = values[1]
        probe = deepcopy(self.result["word"]["hosts"]["gpu"])
        probe["tokens"]["1-YES"][1] = -1
        result = report.completed(probe, self.main["gpu"], run)
        self.assertFalse(result["stable"])
        self.assertEqual(result["prefix_misses"], ["1-YES"])
        self.assertEqual(result["misses"], [[1, 1, "an-YES"]])
