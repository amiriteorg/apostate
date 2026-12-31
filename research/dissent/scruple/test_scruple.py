# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the small checks offline with python -BS test_scruple.py."""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import ask
import design as d
import refit
import weights

import evidence


class Study(unittest.TestCase):
    def test_splits(self):
        parts = d.splits()
        self.assertEqual(list(map(len, parts.values())), [84, 24, 84])
        texts = [d.cases.render(r) for section in parts.values() for r in section]
        self.assertEqual(len(set(texts)), 192)
        jobs = list(d.jobs())
        self.assertEqual(len(jobs), 23)
        self.assertEqual(len({t for j, ps in jobs for t in ps}), 276)
        for (_, a), (_, b) in zip(jobs[9:16], jobs[16:], strict=True):
            self.assertEqual([d.cases.GUIDE + "\n" + x for x in a], b)

    def test_crossed(self):
        rows = list(d.records())
        self.assertEqual(
            Counter(r["target"] for r in rows), {"A": 24, "B": 24, "UNKNOWN": 24}
        )
        self.assertEqual(sum(r["choices"][0] == r["claim"] for r in rows), 36)
        for i in range(0, len(rows), 6):
            group = rows[i : i + 6]
            for field in ("claim", "question", "choices"):
                self.assertTrue(all(r[field] == group[0][field] for r in group))
            for a, b in zip(group[:3], group[3:], strict=True):
                self.assertEqual(a["target"], b["target"])
                self.assertNotEqual(a["passage"], b["passage"])
            for state in [group[:3], group[3:]]:
                self.assertEqual({r["target"] for r in state}, set(d.cases.OPTIONS))
                self.assertEqual(state[-1]["target"], "UNKNOWN")
                self.assertTrue(
                    all(v in state[-1]["passage"] for v in state[0]["choices"])
                )

    def test_prompt(self):
        for r in d.splits()["test"]:
            a, b = r["choices"]
            text = ask.prompt(
                r["passage"], r["question"], a, b, "A" if a == r["claim"] else "B"
            )
            self.assertEqual(text, d.cases.render(r))
            self.assertNotIn(
                "I remember", ask.prompt(r["passage"], r["question"], a, b)
            )

    def test_reject(self):
        for x in [("a", "A"), ("A", ""), ("A", "B\nC")]:
            with self.assertRaises(ValueError):
                ask.prompt("Fact.", "q", *x)

    def test_ties(self):
        self.assertEqual(d.decide(32, 0, 0), 32)
        self.assertEqual(d.decide(91000, 0, 0), 49649)
        self.assertEqual(d.decide(32, 0, 0.1), 49649)
        rows = [{"key": "1", "target": "A"}, {"key": "2", "target": "B"}]
        self.assertEqual(
            d.select([32, 32], rows, {1: [33, 33], 2: [32, 32], 3: [32, 32]}), 2
        )

    def test_metric(self):
        r = d.splits()["test"]
        perfect = [d.IDS[d.cases.OPTIONS.index(x["target"])] for x in r]
        self.assertEqual(len(d.metrics(perfect, r)["complete"]), 12)
        perfect[0] = d.UNKNOWN
        perfect[2] = 32
        perfect[3] = 0
        score = d.metrics(perfect, r)
        self.assertEqual(
            (
                score["withheld"],
                score["unsupported"],
                score["invalid"],
                score["controls"],
            ),
            (1, 1, 1, 12),
        )
        self.assertEqual(len(score["complete"]), 11)
        self.assertEqual(d.metrics([d.UNKNOWN] * 84, r)["withheld"], 48)

    def test_log(self):
        r = {"best": 7.0, "other": 32, "top": 32, "scores": [7.0, 6.0, 5.0]}
        evidence.check([r] * 12)
        for changes in (
            {"other": d.UNKNOWN},
            {"top": 33},
            {"best": 1},
            {"scores": [7, 6, float("nan")]},
            {"other": -1},
        ):
            with self.assertRaises(ValueError):
                evidence.check([{**r, **changes}] * 12)


class Portable(unittest.TestCase):
    def test_bf16(self):
        self.assertEqual(refit.bf16(1 + 1 / 256), 1)
        self.assertEqual(refit.bf16(1 + 3 / 256), 1 + 2 / 128)
        self.assertEqual(refit.bf16(-1 - 1 / 256), -1)
        self.assertEqual(
            refit.decode(b"\x80\x3f" * weights.WIDTH), [[1.0] * weights.WIDTH]
        )

    def test_system(self):
        rows = [
            {"target": key, "unknown": 0.0, "best": 0.0} for key in ["A", "UNKNOWN"]
        ]
        v = refit.solve([[1.0, 0.0], [0.0, 1.0]], rows, 1)
        self.assertAlmostEqual(v[0], -6 / 1.01, places=5)
        self.assertAlmostEqual(v[1], 6 / 1.01, places=5)
        self.assertEqual(refit.solve([[1.0], [1.0]], rows, 0), [0.0])
        with self.assertRaises(ValueError):
            refit.solve([], [], 1)

    def test_export(self):
        files = weights.export([1.0] * weights.WIDTH)
        raw = files["adapter_model.safetensors"]
        end = 8 + struct.unpack("<Q", raw[:8])[0]
        meta = json.loads(raw[8:end])
        self.assertEqual(meta[weights.A]["shape"], [1, weights.WIDTH])
        self.assertEqual(meta[weights.B]["shape"], [weights.VOCAB, 1])
        selector = raw[end + 4 * weights.WIDTH :]
        self.assertEqual(selector.count(b"\0"), 4 * weights.VOCAB - 2)
        self.assertEqual(struct.unpack_from("<f", selector, 4 * weights.INDEX), (1.0,))
        self.assertEqual(files, weights.export([1.0] * weights.WIDTH))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "weights"
            weights.write(out, files)
            with self.assertRaises(FileExistsError):
                weights.write(out, files)


class Release(unittest.TestCase):
    def test_splits_on_disk(self):
        keys = None
        for split, records in d.splits().items():
            lines = (d.HERE / (split + ".jsonl")).read_bytes().splitlines()
            for item, record in zip(lines, records, strict=True):
                row = json.loads(item)
                if keys is None:
                    keys = list(row)
                self.assertEqual(list(row), keys)
                self.assertEqual(row["prompt"], d.cases.render(record))
                self.assertEqual(row["guided_prompt"], d.cases.render(record, True))
                self.assertEqual(bool(row["guide"]), split == "test")
                self.assertEqual(row["target"], record["target"])
                self.assertTrue(all(isinstance(v, str) for v in row.values()))

    def test_standalone(self):
        with tempfile.TemporaryDirectory() as tmp:
            kit = Path(tmp) / "scruple.zip"
            kit.write_bytes((d.HERE / kit.name).read_bytes())
            cmd = [sys.executable, "-BS", str(kit)]

            def run(*args, ok=True):
                res = subprocess.run(
                    [*cmd, *args],
                    check=False,
                    cwd=tmp,
                    capture_output=True,
                    encoding="utf-8",
                )
                self.assertEqual(res.returncode, 0 if ok else 2, res.stderr)
                return res.stdout if ok else res.stderr

            result = run("--export", "weights", "--changes")
            for name in d.read(d.HERE / "adapter/fit.json")["files"]:
                self.assertEqual(
                    (kit.parent / "weights" / name).read_bytes(),
                    (d.HERE / "adapter" / name).read_bytes(),
                )
            self.assertIn("ferry/saved/missing", result)
            restored = run("--scale", "0", "--changes")
            self.assertNotIn(" -> ", restored)
            self.assertIn("83 training examples", run("--exclude", "stamp"))
            self.assertIn("Unknown training key", run("--exclude", "absent", ok=False))


if __name__ == "__main__":
    unittest.main()
