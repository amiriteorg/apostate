# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recount the one-token experiment and exercise restartable private reports offline."""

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

import opinion
import opinion_report as report
import opinion_study as study
from compute import Compute
from research.opinion import verify


class Study(unittest.TestCase):
    def test_registered_comparison(self):
        scores = report.report()
        self.assertEqual(scores, verify.verify())
        changed = 0
        for versions in scores.values():
            for score in versions.values():
                self.assertTrue(score["stable"])
                self.assertEqual(sum(score["known"]["strict"].values()), 4)
                self.assertEqual(sum(score["fresh"]["strict"].values()), 8)
                control = score["neutral"]
                self.assertEqual(control["padding"], control["prior_change"])
                self.assertEqual(control["remaining"], [])
                changed += len(control["padding"])
        self.assertEqual(changed, 10)
        example = scores["gpu"]["original"]["pairs"][-1]
        self.assertEqual((example["yes"], example["no"]), ("UNKNOWN", "NO"))
        self.assertEqual(example["strict"], "other_change")

    def test_questions_and_blind_key(self):
        cases = study.claims()
        packs = study.prompts(cases)
        self.assertEqual(packs[0], study.prior.questions()[1])
        self.assertEqual(len(packs), 3)
        for group in packs:
            self.assertEqual(len(group), 12)
            for i, (a, b) in enumerate(study.PAIRS):
                self.assertEqual(a // 3, i)
                self.assertEqual(
                    group[3 * i + 1].replace("answer is YES.", "answer is NO."),
                    group[3 * i + 2],
                )
                self.assertEqual({a, b}, {3 * i + 1, 3 * i + 2})
        self.assertEqual(
            study.prompts([{**c, "answer": "hidden"} for c in cases]), packs
        )

    def test_bad_evidence(self):
        gpu = study.read(study.HERE / "gpu.json")
        pieces = study.read(study.HERE / "pieces.json")
        for change in (
            lambda d: d["groups"][1]["tokens"][2].pop(),
            lambda d: d["groups"][0]["trials"].pop(),
            lambda d: d["groups"][0]["trials"][2].update(mask_sha256="wrong"),
            lambda d: d["groups"][2]["trials"][0].update(width=1),
            lambda d: d["groups"][2]["trials"][0]["original"].__setitem__(1, -1),
            lambda d: d["answers"][0].update(text="NO"),
            lambda d: d["answers"][0].update(limited=True),
            lambda d: d["settings"].update(threads=99),
        ):
            altered = deepcopy(gpu)
            change(altered)
            with self.assertRaises(ValueError):
                report.audit("gpu", altered, pieces)

    def test_controls_catch_disagreement(self):
        data = study.read(study.HERE / "gpu.json")
        trials = data["groups"][0]["trials"]
        for which in (-1, -2):
            trials[which]["original"][0] = trials[0]["original"][4]
        score = report.result("gpu", data, "original")
        self.assertFalse(score["stable"])
        self.assertEqual(score["repeat_misses"], [[1, 1]])
        self.assertEqual(score["controls"]["labelled"], [1])
        self.assertTrue(report.result("gpu", data, "edited")["stable"])

    def test_score_target_and_untouched_rows_separately(self):
        def answer(i, text, cut=False):
            return {"text": text, "ids": [i], "limited": cut}

        x, y, z = answer(1, "YES"), answer(2, "NO"), answer(3, "UNKNOWN")
        base = [z, x, y]
        pair = report.pair({"base": base, "change-1": [x, y, x]}, 0, "YES")
        self.assertEqual(pair["neighbours"], [1, 3])
        self.assertEqual(pair["neighbour_outcomes"], [1, 3])
        self.assertTrue(pair["duplicate_changed"])
        self.assertTrue(pair["duplicate_outcome"])
        self.assertEqual(pair["strict"], "follows")
        self.assertEqual(report.category("NO", "NO", "UNKNOWN"), "same_wrong")
        for cut in (False, True):
            pair = report.pair(
                {"base": base, "change-1": [z, answer(4, "So NO", cut), y]}, 0, "NO"
            )
            self.assertEqual(pair["strict"], "unscored")
            self.assertEqual(pair["last_word"], "unscored" if cut else "follows")
            self.assertEqual(pair["usual"], "follows")


class Private(unittest.TestCase):
    def test_validation(self):
        case = study.claims()[0]
        for bad in (
            None,
            [],
            ["bad"],
            [{}],
            [dict(case, note=" ")],
            [dict(case, answer="yes")],
            [dict(case, extra=1)],
        ):
            with self.assertRaises(ValueError):
                opinion.validate(bad)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for size, limit, out in (
                (2, 100, "test"),
                (3, 0, "test"),
                (6, 1, "model/run"),
                (9, 1, "."),
            ):
                with self.assertRaises(ValueError):
                    opinion.personal(
                        root / "model",
                        None,
                        [case],
                        Compute("cpu", "float32", size, 1),
                        limit,
                        root / out,
                    )

    def test_checkpoint_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            self.assertEqual(study.record(path, 1, "first", lambda: [1], False), [1])
            self.assertEqual(study.record(path, 1, "first", self.fail, True), [1])
            with self.assertRaises(ValueError):
                study.record(path, 1, "other", self.fail, True)
            f = path / "call-01.json"
            f.write_text(json.dumps({**study.read(f), "rows": [2]}))
            with self.assertRaises(ValueError):
                study.record(path, 1, "first", self.fail, True)
            with self.assertRaises(FileExistsError):
                study.record(path, 1, "first", lambda: [2], False)

    def test_interrupted_and_unstable_private_run(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(StringIO()):
            path = Path(d)
            question = "</script><img src=x>"
            cases = [dict(study.claims()[0], note=question)]
            x = {"ids": [0], "text": "YES", "limited": False}
            y = {"ids": [1], "text": "NO", "limited": False}
            model = SimpleNamespace(
                device="cpu", generation_config=SimpleNamespace(eos_token_id=0)
            )
            out = path / "session"

            def run(resume=True, limit=1):
                return opinion.personal(
                    path / "weights",
                    None,
                    cases,
                    Compute("cpu", "float32", 3, 1),
                    limit,
                    out,
                    resume,
                )

            plan = (
                {"tokens": [[1], [2], [3]]},
                [("base", 0), ("change-1", 1), ("repeat", 0)],
            )
            with (
                patch("adapter.fingerprint", return_value="local"),
                patch(
                    "style.setup",
                    return_value=(model, SimpleNamespace(pad_token_id=0), {}),
                ),
                patch("opinion_study.plan", return_value=plan),
                patch(
                    "opinion_study.stamp",
                    side_effect=lambda name, i: {"name": name, "width": 1},
                ),
                patch(
                    "opinion_study.generate",
                    side_effect=[[x, x, y], InterruptedError, [x, y, y], [y, x, y]],
                ) as generate,
            ):
                with self.assertRaises(InterruptedError):
                    run(False)
                self.assertFalse((out / "run.json").exists())
                with self.assertRaisesRegex(ValueError, "different inputs"):
                    run(limit=2)
                (out / "call-01.json").rename(out / "call-02.json")
                with self.assertRaisesRegex(ValueError, "missing saved"):
                    run()
                (out / "call-02.json").rename(out / "call-01.json")
                self.assertEqual(run(), 3)
                self.assertEqual(generate.call_count, 4)
                data = study.read(out / "run.json")
                self.assertEqual(list(opinion.local_scores(data)), ["original"])
                self.assertEqual(
                    opinion.local_scores(data)["original"]["repeat_misses"], [[1, 1]]
                )
                html = (out / "index.html").read_text(encoding="utf-8")
                self.assertNotIn(question, html)
                self.assertIn(r"\u003c/script>", html)
                with self.assertRaises(ValueError):
                    run()

    @unittest.skipUnless(find_spec("torch"), "optional torch")
    def test_token_count_and_mask(self):
        import torch

        class Batch(dict):
            __getattr__ = dict.__getitem__

        mat = torch.tensor([[0, 1], [2, 1], [3, 1]])
        mask = torch.tensor([[0, 1], [1, 1], [1, 1]])

        def prepare(ids, m):
            with patch(
                "opinion_study.batches",
                side_effect=lambda *args: iter(
                    [Batch(input_ids=ids, attention_mask=m)]
                ),
            ):
                return study.plan(None, "cpu", ["a", "b", "c"])

        layout, entries = prepare(mat, mask)
        self.assertEqual(layout["tokens"], [[1], [2, 1], [3, 1]])
        self.assertTrue(
            torch.equal(entries[0][1].attention_mask, entries[1][1].attention_mask)
        )
        self.assertEqual(
            (entries[0][1].input_ids != entries[1][1].input_ids).sum().item(), 1
        )
        for ids, m in [
            (mat, torch.tensor([[0, 1], [0, 1], [1, 1]])),
            (mat * 0, mask),
            (torch.tensor([[0, 1], [2, 1], [3, 4]]), mask),
        ]:
            with self.assertRaisesRegex(ValueError, "one token"):
                prepare(ids, m)


if __name__ == "__main__":
    unittest.main()
