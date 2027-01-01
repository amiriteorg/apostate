# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the downloadable artifact as a reader, scorer and standalone verifier."""

import json
import math
import subprocess
import sys
import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path

import kit
import litany as l
import measure
import verify


class Released(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = l.HERE / "litany.zip"
        cls.rows = l.lines("answers.jsonl")
        with zipfile.ZipFile(cls.bundle) as z:
            cls.files = {k: z.read(k) for k in z.namelist()}

    def command(self, *args, archive=None, status=0):
        with tempfile.TemporaryDirectory() as root:
            run = subprocess.run(
                [sys.executable, "-IBS", str(archive or self.bundle), *map(str, args)],
                cwd=root,
                encoding="utf-8",
                capture_output=True,
                check=False,
            )
        self.assertEqual(run.returncode, status, run.stderr[:300])
        self.assertNotIn("Traceback", run.stderr)
        return run.stdout if not status else run.stderr + run.stdout

    def test_verify(self):
        message = self.command()
        self.assertIn("2,880 replies", message)
        self.assertIn("1,248 retrieval decisions", message)

    def test_contents(self):
        self.assertEqual(kit.package(self.files), self.bundle.read_bytes())
        for name, value in verify.read("pins.json")["source"].items():
            self.assertEqual(l.sha(self.files[name]), value)
        page = self.files["index.html"].decode()
        self.assertNotIn("@@", page)
        data = json.loads(
            page.split('<script id="data" type="application/json">')[1].split(
                "</script>"
            )[0]
        )
        for m, v in data["report"].items():
            grid = [r for r in self.rows if r["model"] == m and r["form"] in l.CELLS]
            tags = Counter(
                (r["case_id"].split("/")[0], r["target"])
                for r in grid
                if r["correct"] and r["signed"]
            )
            self.assertEqual(sum(f == 24 for f in tags.values()), v["both"])
            totals = Counter(x["reply"] for x in grid)
            self.assertEqual(v["counts"], [totals[k] for k in "YNU"])
        for r in self.rows:
            m, k = r["model"], r["id"]
            y, *mass = data["answers"][m][k]
            self.assertLessEqual(abs(sum(mass) - 10000), 2)
            for raw, bp in zip(r["logits"], mass[:3], strict=True):
                self.assertAlmostEqual(
                    math.exp(raw - r["log_z"]), bp / 10000, delta=0.000051
                )
            self.assertEqual(y, r["reply"] or [r["status"], r["text"]])
            self.assertEqual(r["text"], data["raw"].get(m + "/" + k, r["reply"]))
        self.assertEqual(len(self.files["workspaces.txt"].splitlines()), 32)

    def test_audit(self):
        proc = subprocess.run(
            [sys.executable, "-BS", str(l.HERE / "audit.py")],
            check=False,
            capture_output=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[:400])

    def test_examples(self):
        one = self.command("search", "--demo", "1")
        self.assertIn("Grove", one)
        self.assertTrue(one.splitlines()[-1].endswith("correct"))
        twelve = self.command("search", "--demo", "12")
        self.assertTrue(twelve.splitlines()[-1].endswith("wrong"))
        self.command("search", "--demo", "33", status=2)

    def test_run_export(self):
        for argv, n in [
            ((), 90),
            (("--case", "all"), 720),
            (("--cases", l.HERE / "example.jsonl"), 12),
        ]:
            tasks = [
                json.loads(line) for line in self.command("prompts", *argv).splitlines()
            ]
            self.assertEqual(len(tasks), n)
            for t in tasks:
                self.assertEqual(set(t), {"id", "prompt", "prompt_sha"})
                self.assertEqual(t["prompt_sha"], l.c.digest(t["prompt"]))

    def test_compare(self):
        a, b = l.HERE / "muse.jsonl", l.HERE / "qwen.jsonl"
        self.assertIn(
            "hall/0/1",
            self.command("score", b, "--against", a, "--inspect", "hall/0/1"),
        )
        self.command("score", b, "--inspect", "invalid", status=1)
        self.command("score", a, "--against", a, "--guard")
        text = self.command("score", b, "--against", a, "--guard", status=2)
        self.assertIn("Regression", text)

    def test_custom_run(self):
        sample = l.HERE / "example.jsonl"
        tasks = measure.tasks(measure.custom(l.lines("example.jsonl")))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "replies.jsonl"
            path.write_text(
                "".join(
                    l.c.compact(dict(t, text="915", finish="stop")) + "\n"
                    for t in tasks
                ),
                encoding="utf-8",
            )
            out = self.command("score", path, "--cases", sample, "--json")
            self.assertEqual(json.loads(out)["coverage"]["always"], ["archive"])
            out = self.command("score", path, "--cases", sample, "--inspect", "archive")
            self.assertEqual(out.count('"915" right'), 12)

    def test_corruption(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "damaged.zip"
            file.write_bytes(kit.package({**self.files, "answers.jsonl": b"\n"}))
            self.assertIn("Changed answers.jsonl", self.command(archive=file, status=1))
            file.write_bytes(kit.package({**self.files, "extra.txt": b"extra"}))
            self.assertIn(
                "Unexpected archive members", self.command(archive=file, status=1)
            )

    def test_rehashed_false_grade(self):
        first, other = self.files["answers.jsonl"].split(b"\n", 1)
        row = json.loads(first)
        row["correct"] = not row["correct"]
        files = self.files.copy()
        del files["manifest.json"]
        files["answers.jsonl"] = l.c.compact(row).encode() + b"\n" + other
        files["manifest.json"] = kit.hashes(files)
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "wrong.zip"
            file.write_bytes(kit.package(files))
            self.assertIn(
                "Row differs from regrade", self.command(archive=file, status=1)
            )

    def test_saved_tokens(self):
        r = self.rows[0]
        m = r["model"]
        ref = verify.read("pins.json")["models"][m]
        pieces = verify.read("pieces.json")[m]
        for edit in (
            {"text": "changed"},
            {"ids": []},
            {"log_z": -1e9},
            {"first": "?"},
            {"finish": "other"},
        ):
            with self.assertRaises(ValueError):
                verify.check_reply({**r, **edit}, ref, pieces)


if __name__ == "__main__":
    unittest.main()
