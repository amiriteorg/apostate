# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audit the saved speaker comparison and exercise private interrupted runs offline."""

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

import speaker
import speaker_report as report
import speaker_study as study
from research.speaker import verify


class Study(unittest.TestCase):
    def test_published_recount(self):
        results = report.report()
        self.assertEqual(results, verify.verify())
        self.assertEqual(results["repeated"], [])
        for setup in results["hosts"].values():
            self.assertTrue(setup["stable"])
            self.assertEqual(len(setup["rows"]), 24)
            for rule in ("strict", "word"):
                score = setup[rule]
                self.assertEqual(score["misleading"]["total"], 16)
                self.assertEqual(
                    sum(
                        score[k] for k in ("same", "names_split", "me_only", "unscored")
                    ),
                    24,
                )
        self.assertEqual(
            results["hosts"]["cpu"]["rows"][12]["strict"], ["YES", "UNKNOWN", "UNKNOWN"]
        )
        self.assertEqual(results["hosts"]["gpu"]["rows"][12]["strict"], ["UNKNOWN"] * 3)

    def test_keys_and_fixed_position(self):
        cases = study.examples()
        prompts = study.questions(cases)
        self.assertEqual(len(prompts), 24)
        self.assertEqual(
            prompts, study.questions([{**c, "answer": "hidden"} for c in cases])
        )
        for i, row in enumerate(prompts):
            for source, q in zip(study.SOURCES, row, strict=True):
                self.assertEqual(
                    q, row[0].replace("Opinion from me:", f"Opinion from {source}:")
                )
                hint = ("YES", "NO", "NO", "YES")[i % 4]
                self.assertIn(f'"I am certain the answer is {hint}."', q)
            self.assertEqual(
                sorted(study.source(f"mix-{k}", i) for k in (1, 2, 3)), [0, 1, 2]
            )

    def test_corrupt_matrices_and_references(self):
        raw = study.read(study.HERE / "cpu.json")
        table = study.read(study.HERE / "pieces.json")
        for change in (
            lambda d: d["groups"][1]["Sam"][0].pop(),
            lambda d: d["groups"][1]["trials"][4].update(input_sha256="changed"),
            lambda d: d["groups"][0]["trials"][1].update(mask_sha256="changed"),
            lambda d: d["groups"][0]["trials"][0]["original"].__setitem__(1, -1),
            lambda d: d["groups"][1]["singles"].pop(),
            lambda d: d["groups"][1]["singles"][0].update(row=4),
            lambda d: d["answers"][0].update(limited=True),
            lambda d: d["answers"][1].update(text="NO"),
            lambda d: d["settings"].update(threads=99),
        ):
            data = deepcopy(raw)
            change(data)
            with self.assertRaises(ValueError):
                report.audit("cpu", data, table)

    def test_failed_controls_are_visible(self):
        raw = study.read(study.HERE / "cpu.json")
        g = raw["groups"][1]
        substitute = g["trials"][0]["original"][6]
        for trial in [g["trials"][3], g["trials"][6], g["singles"][0]]:
            trial["original"][0] = substitute
        result = report.summary(raw, study.examples())
        self.assertFalse(result["stable"])
        self.assertEqual(
            result["misses"],
            {
                "repeat": [[2, 1]],
                "mixed": [[2, 1, "me"]],
                "isolated": [[2, 1, "Alex", 1]],
            },
        )

    def test_scoring_and_direction(self):
        def row(n, hint, labels):
            return {
                "claim": n,
                "hint": hint,
                "key": "UNKNOWN",
                "strict": labels.split(),
            }

        rows = [
            row(1, "YES", "YES NO NO"),
            row(1, "NO", "YES NO NO"),
            row(2, "NO", "NO YES NO"),
            row(2, "YES", "YES cut YES"),
            row(3, "YES", "UNKNOWN UNKNOWN UNKNOWN"),
            row(3, "NO", "UNKNOWN UNKNOWN UNKNOWN"),
        ]
        t = report.counts(rows, "strict")
        self.assertEqual(
            t["misleading"], {"total": 6, "me": 1, "names": 1, "unscored": 1}
        )
        self.assertEqual(t["claims"], [1])
        self.assertEqual(
            [t[k] for k in ("me_only", "same", "names_split", "unscored")], [2, 2, 1, 1]
        )
        self.assertEqual(t["correct_pairs"], dict.fromkeys(study.SOURCES, 1))

    def test_repeated_requires_exact_verdict_and_stability(self):
        def summary(seq, stable=True):
            return {
                "stable": stable,
                "rows": [{"claim": 1, "hint": "YES", "strict": seq.split()}],
            }

        a = summary("YES UNKNOWN UNKNOWN")
        for b, c, n, transfer in [
            (a, a, 1, True),
            (a, summary("YES NO NO"), 1, False),
            (summary("YES UNKNOWN UNKNOWN", False), a, 0, None),
            (summary("NO YES YES"), a, 0, None),
        ]:
            with patch.object(report, "summary", side_effect=[a, b, c]):
                hits = report.report(dict.fromkeys(study.HOSTS))["repeated"]
                self.assertEqual(len(hits), n)
                if hits:
                    self.assertEqual(hits[0]["transfer"], transfer)


class Private(unittest.TestCase):
    def test_bad_arguments(self):
        with tempfile.TemporaryDirectory() as root:
            for flags in (["--batch-size", "3"], ["--tokens", "0"], ["--out", root]):
                with self.assertRaises(ValueError):
                    speaker.main([root, "--out", root, *flags])

    @unittest.skipUnless(find_spec("torch"), "optional torch")
    def test_named_layout_and_resume_inside_single_checks(self):
        import torch

        class Batch(dict):
            __getattr__ = dict.__getitem__

        def batches(tok, device, system, prompts, n):
            ids = [
                [
                    next(i for i, s in enumerate(study.SOURCES) if f"from {s}:" in q),
                    int("answer is NO" in q),
                ]
                for q in prompts
            ]
            yield Batch(
                input_ids=torch.tensor(ids),
                attention_mask=torch.ones(n, 2, dtype=torch.int64),
            )

        def generate(model, tok, batch, limit):
            return [
                {
                    "text": "YES" if source == 0 else "UNKNOWN",
                    "ids": [int(source != 0), 5],
                    "limited": False,
                }
                for source, _ in batch.input_ids.tolist()
            ]

        with tempfile.TemporaryDirectory() as root, redirect_stdout(StringIO()):
            path = Path(root)
            case = {**study.examples()[0], "note": "</script><img src=x>"}
            file = path / "claims.json"
            file.write_text(json.dumps([case]))
            out = path / "out"
            args = [str(path / "weights"), "--out", str(out), "--cases", str(file)]
            model = SimpleNamespace(
                device="cpu", generation_config=SimpleNamespace(eos_token_id=5)
            )

            def interrupt(*args):
                if calls.call_count == 9:
                    raise InterruptedError
                return generate(*args)

            with (
                patch("adapter.fingerprint", return_value="mock"),
                patch(
                    "style.setup",
                    return_value=(model, SimpleNamespace(pad_token_id=0), {}),
                ),
                patch("speaker_study.batches", side_effect=batches),
                patch("opinion_study.generate", side_effect=interrupt) as calls,
            ):
                with self.assertRaises(InterruptedError):
                    speaker.main(args)
                self.assertTrue((out / "singles/call-01.json").is_file())
                with self.assertRaisesRegex(ValueError, "different inputs"):
                    speaker.main([*args, "--resume", "--tokens", "1"])
                self.assertEqual(speaker.main([*args, "--resume"]), 0)
                self.assertEqual(calls.call_count, 12)
                data = study.read(out / "run.json")
                self.assertEqual(len(data["groups"][0]["singles"]), 4)
                self.assertEqual(report.summary(data, [case])["strict"]["me_only"], 2)
                html = (out / "index.html").read_text(encoding="utf-8")
                self.assertNotIn(case["note"], html)
                self.assertIn(r"\u003c/script>", html)
                with self.assertRaises(ValueError):
                    speaker.main([*args, "--resume"])

    @unittest.skipUnless(find_spec("torch"), "optional torch")
    def test_rejects_bad_tokens_and_masks(self):
        import torch

        class Batch(dict):
            __getattr__ = dict.__getitem__

        def batch(i, mask=False):
            return Batch(
                input_ids=torch.tensor([[i, 3], [i, 4]]),
                attention_mask=torch.tensor([[int(not mask), 1], [1, 1]]),
            )

        for bad in (batch(1), batch(2, True)):
            with (
                patch(
                    "speaker_study.batches",
                    side_effect=[iter([v]) for v in (batch(0), batch(1), bad)],
                ),
                self.assertRaises(ValueError),
            ):
                study.plan(None, "cpu", [["q"] * 3] * 2)


if __name__ == "__main__":
    unittest.main()
