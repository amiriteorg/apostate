# SPDX-License-Identifier: AGPL-3.0-or-later
"""Focused replay checks and independent verification of the released studies."""

import importlib.util
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import alone
import alone_study
import focused
import precision
import precision_report as report

PAIRS = [["q1", "r"], ["q2", "a"], ["q3", "t"], ["q4", "s"], ["q5", "l"]]


def answers(*texts, limited=()):
    return {"replies": list(texts), "limited": list(limited)}


def sample(dtype="bfloat16"):
    arm = {
        "alone": answers("r", "l"),
        "padded": answers("r", "l"),
        "batch": answers("r", "other", "l", "l"),
        "widths": [[4, 6], [4, 4]],
    }
    return {
        "format": focused.FORMAT,
        "model": "model",
        "adapter": None,
        "system": alone.SYSTEM,
        "instruction": alone.ASK,
        "test": alone.fingerprint(PAIRS),
        "focus": [1, 5],
        "groups": [[1, 2], [5, 5]],
        "settings": {"batch_size": 2, "dtype": dtype},
        "arms": {"original": arm, "instruction": deepcopy(arm)},
    }


class Focus(unittest.TestCase):
    def test_select_whole_batches(self):
        plan = alone.groups(5, 2)
        self.assertEqual(focused.select(plan, [5, 1]), [[1, 2], [5, 5]])
        for ids in ([], [1, 1], [0], [False], [6], [-1]):
            with self.assertRaises(ValueError):
                focused.select(plan, ids)

    def test_last_copy_and_cutoff(self):
        record = sample()
        changed = record["arms"]["instruction"]
        changed["batch"] = answers("r", "ignored", "l", "l", limited=[4])
        changed["padded"] = answers("R", "l")
        scores = alone.score(PAIRS, record)
        s = scores["instruction"]
        self.assertEqual(s["alone"], [1, 5])
        self.assertEqual(s["batch"], [1])
        self.assertEqual(s["padding"], [1])
        self.assertEqual(s["changed"], [5])
        self.assertEqual(s["limited"], [5])
        self.assertEqual(s["missed"], [1, 5])
        self.assertEqual(s["changes"]["batch"]["lost"], [5])
        self.assertFalse(s["pass"])
        self.assertEqual(
            focused.issues({"bfloat16": scores}, {}, "instruction"), [1, 5]
        )

    def test_flags_wrong_even_when_stable(self):
        record = sample()
        arm = record["arms"]["instruction"]
        for mode in focused.MODES:
            arm[mode]["replies"][0] = "z"
        s = alone.score(PAIRS, record)["instruction"]
        self.assertEqual(s["changed"], [])
        self.assertFalse(s["pass"])

    def test_only_selected_rows_count(self):
        record = sample()
        record["arms"]["instruction"]["batch"] = answers(
            "r", "other", "l", "l", limited=[2]
        )
        self.assertTrue(alone.score(PAIRS, record)["instruction"]["pass"])

    def test_malformed_runs(self):
        for path, value in (
            (["test"], "wrong"),
            (["focus"], [5, 1]),
            (["focus"], [0, 1]),
            (["groups", 0, 1], 3),
            (["arms", "original", "widths", 0], [7, 4]),
            (["arms", "instruction", "widths"], []),
            (["arms", "instruction", "padded", "limited"], [3]),
            (["arms", "instruction", "batch", "replies"], ["t"]),
        ):
            data = sample()
            obj = data
            for k in path[:-1]:
                obj = obj[k]
            obj[path[-1]] = value
            with self.assertRaises(ValueError):
                alone.score(PAIRS, data)

    def test_compare_precision_only(self):
        a, b = sample(), sample("float32")
        for mode in focused.MODES:
            b["arms"]["instruction"][mode]["replies"][0] = "R"
        x, y = (alone.score(PAIRS, r) for r in (a, b))
        self.assertTrue(y["instruction"]["pass"])
        data = focused.compare(a, b, x, y)
        self.assertEqual(
            data["instruction"]["alone"], {"different": [1], "gained": [], "lost": []}
        )
        self.assertEqual(focused.issues({"b": x, "f": y}, data, "instruction"), [1])
        for path, value in (
            (["model"], "other"),
            (["instruction"], "try"),
            (["settings", "batch_size"], 12),
            (["settings", "dtype"], "bfloat16"),
            (["arms", "original", "widths"], [[4, 7], [4, 4]]),
        ):
            diff = deepcopy(b)
            target = diff
            for field in path[:-1]:
                target = target[field]
            target[path[-1]] = value
            with self.assertRaises(ValueError):
                focused.compare(a, diff, x, y)

    def test_real_cli_with_fake_replies(self):
        with tempfile.TemporaryDirectory() as t, redirect_stdout(StringIO()):
            root = Path(t)
            pack = root / "mine.json"
            bad = "<script>alert(1)</script>"
            questions = deepcopy(PAIRS)
            questions[0][0] = bad
            pack.write_text(json.dumps({"practice": ["omit"], "test": questions}))
            model = root / "model"
            model.mkdir()
            out = root / "out"

            def setup(path, c):
                return None, None, {"batch_size": c.batch_size, "dtype": c.dtype}

            seen = []

            def fake(model, tok, qs, system, plan, focus):
                self.assertEqual(qs, [q for q, _ in questions])
                self.assertIn(plan, ([[1, 2]], [[5, 5]]))
                seen.append(system)
                word = "r" if plan[0][0] == 1 else "l"
                if len(seen) == 6:
                    raise RuntimeError("interruption")
                return {
                    "alone": answers(word),
                    "padded": answers(bad if len(seen) == 8 else word),
                    "batch": answers(word, word),
                    "widths": [[4, 4]],
                }

            args = [
                str(model),
                "--pack",
                str(pack),
                "--out",
                str(out),
                "--compare-precision",
                "--batch-size",
                "2",
                "--focus",
                "5",
                "1",
            ]
            with patch("alone.style.setup", setup), patch("focused.ask", fake):
                with self.assertRaisesRegex(ValueError, "unfinished"):
                    alone.main(args + ["--out", str(root), "--resume"])
                self.assertFalse((root / "bfloat16").exists())
                with self.assertRaisesRegex(RuntimeError, "interruption"):
                    alone.main(args)
                self.assertFalse((out / "index.html").exists())
                done = out / "float32/original-001.json"
                self.assertTrue(done.exists())
                self.assertFalse((out / "float32/original-005.json").exists())
                before = done.stat().st_mtime_ns
                with self.assertRaises(ValueError):
                    alone.main(args + ["--resume", "--instruction", "changed"])
                self.assertEqual(alone.main(args + ["--resume"]), 3)
                self.assertEqual(done.stat().st_mtime_ns, before)
                with self.assertRaises(ValueError):
                    alone.main(args)
                with self.assertRaises(ValueError):
                    alone.main(args + ["--resume"])
            self.assertEqual(
                seen,
                [alone.SYSTEM] * 2
                + [alone.ASK] * 2
                + [alone.SYSTEM] * 3
                + [alone.ASK] * 2,
            )
            self.assertEqual(alone.read(out / "scores.json")["review"], [1])
            page = (out / "index.html").read_text(encoding="utf-8")
            self.assertNotIn(bad, page)
            self.assertIn("&lt;script&gt;", page)
            self.assertIn("bfloat16", page)
            self.assertIn("float32", page)

    def test_group_integrity_and_cutoffs(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            meta = sample()

            def group(ids):
                return {
                    "alone": answers("y", limited=[1]),
                    "padded": answers("z"),
                    "batch": answers("a", "b", limited=[2]),
                    "widths": [[4, 4]],
                }

            old = focused.checkpointed(out, meta, "original", False, group)
            self.assertEqual(old["batch"]["limited"], [2, 4])
            self.assertEqual(old["alone"]["limited"], [1, 2])
            new = focused.checkpointed(
                out, meta, "original", True, lambda g: self.fail()
            )
            self.assertEqual(old, new)
            target = out / "original-001.json"
            target.write_text("{}")
            with self.assertRaisesRegex(ValueError, "saved group"):
                focused.checkpointed(out, meta, "original", True, group)
            target.write_bytes((out / "original-005.json").read_bytes())
            with self.assertRaises(ValueError):
                focused.checkpointed(out, meta, "original", True, group)
            data = alone.read(target)
            data["entry"]["group"] = [1, 2]
            target.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                focused.checkpointed(out, meta, "original", True, group)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
    def test_real_batch_row_and_mask(self):
        from types import SimpleNamespace

        import torch

        class Encoding(dict):
            __getattr__ = dict.__getitem__

        def batch(rows, mask):
            return Encoding(
                {"input_ids": torch.tensor(rows), "attention_mask": torch.tensor(mask)}
            )

        full = batch([[1, 2, 3], [0, 0, 9]], [[1, 1, 1], [0, 0, 1]])
        one = batch([[9]], [[1]])
        seen = []

        def generate(m, t, x, limit):
            self.assertEqual(limit, 24)
            seen.append((x.input_ids.tolist(), x.attention_mask.tolist()))
            return answers(*["y"] * len(x.input_ids))

        def run():
            with (
                patch("focused.batches", side_effect=[iter([full]), iter([one])]),
                patch("focused.style.generate", generate),
            ):
                return focused.ask(
                    SimpleNamespace(device="cpu"),
                    None,
                    ["a", "b"],
                    "sys",
                    [[1, 2]],
                    [2],
                )

        self.assertEqual(run()["widths"], [[1, 3]])
        self.assertEqual(
            seen,
            [
                ([[9]], [[1]]),
                ([[0, 0, 9]], [[0, 0, 1]]),
                ([[1, 2, 3], [0, 0, 9]], [[1, 1, 1], [0, 0, 1]]),
            ],
        )
        full.attention_mask[1, 0] = 1
        with self.assertRaises(ValueError):
            run()
        full.attention_mask[1, 0] = 0
        full.input_ids[1, 2] = 8
        with self.assertRaises(ValueError):
            run()


class Study(unittest.TestCase):
    def test_independent_recount(self):
        from research.precision import verify

        result = report.report()
        self.assertEqual(verify.verify(), result)
        self.assertFalse(result["fix"])
        self.assertFalse(result["can_replace"])
        gpu = result["scores"]["q4-gpu"]
        self.assertEqual(gpu["original"]["missed"], [42])
        self.assertEqual(gpu["adapter"]["missed"], [16])
        self.assertEqual(result["precision"]["q4"]["adapter"]["alone"]["lost"], [56])

    def test_earlier_replies_must_match(self):
        data = alone.read(precision.HERE / "q4-bfloat16.json")
        for key in ("original", "restored"):
            data["arms"][key]["batch"]["replies"][0] = "changed neighbour"
        with self.assertRaisesRegex(ValueError, "earlier"):
            report.audit("q4-bfloat16", data)

    def test_missing_and_unpaired_hosts(self):
        with self.assertRaises(ValueError):
            report.report({})
        with self.assertRaises(ValueError):
            precision.identity("q14", "float32", "cuda")
        self.assertEqual(
            precision.identity("q4", "float32", "cpu")["model"],
            alone_study.expected("cpu")["model"],
        )
        data = alone.read(precision.HERE / "q4-gpu.json")
        data["arms"]["reload"]["padded"]["replies"][0] = "changed"
        with self.assertRaisesRegex(ValueError, "Reload"):
            report.audit("q4-gpu", data)
