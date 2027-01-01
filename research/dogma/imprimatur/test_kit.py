# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise the actual ZIP from an empty directory and challenge its claims."""

import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import audit_press
import check_press
import imprimatur as imp
import press
import release_press
from imprimatur import HERE


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = HERE / "imprimatur.zip"
        with zipfile.ZipFile(cls.bundle) as z:
            cls.files = {k: z.read(k) for k in z.namelist()}
        cls.pairs = imp.lines(cls.files["pairs.jsonl"])
        cls.report = json.loads(cls.files["scores.json"])

    def invoke(self, *args, archive=None, status=0):
        with tempfile.TemporaryDirectory() as root:
            proc = subprocess.run(
                [sys.executable, "-IBS", str(archive or self.bundle), *map(str, args)],
                cwd=root,
                encoding="utf-8",
                capture_output=True,
                check=False,
            )
        self.assertEqual(proc.returncode, status, proc.stderr[:500])
        self.assertNotIn("Traceback", proc.stderr)
        return proc.stdout + proc.stderr

    def test_artifact(self):
        self.assertEqual(release_press.archive(self.files), self.bundle.read_bytes())
        self.assertIn("324 paired prompts", self.invoke())
        self.assertEqual(self.report, press.verify())

    def test_independent(self):
        audit_press.audit()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("scores.json", "pairs.jsonl", "controls.jsonl"):
                (root / name).write_bytes(self.files[name])
            audit_press.audit(root)
            modified = imp.lines(self.files["pairs.jsonl"])
            modified[0]["expected"] = "U"
            (root / "pairs.jsonl").write_bytes(imp.encode(modified))
            with self.assertRaises(ValueError):
                audit_press.audit(root)

    def test_replays(self):
        s = check_press.verify()
        rows = imp.lines(self.files["controls.jsonl"])
        self.assertEqual(len(rows), 36)
        for m, amount in s["checks"].items():
            subset = [p for p in self.pairs if p["model"] == m]
            self.assertEqual(len(subset), 162)
            self.assertEqual(
                amount, sum(x["identical"] for x in rows if x["model"] == m)
            )
            for arm in imp.ARMS:
                ref = s["models"][m][arm]
                self.assertEqual(ref["signed"]["n"], 108)
                self.assertEqual(ref["missing"]["n"], 54)
                self.assertEqual(ref["right"], sum(x[arm]["right"] for x in subset))

    def test_prompt_export(self):
        for flags, n in (([], 162), (["--quick"], 54)):
            prompts = imp.lines(self.invoke("prompts", *flags).encode())
            self.assertEqual(len(prompts), n)
            panel = imp.panel(list(imp.records()), imp.SAMPLE if flags else imp.GRID)
            self.assertEqual(prompts, [imp.public(q) for q in panel])

    def test_compare(self):
        for m in imp.MODELS:
            base = HERE / f"{m}-base.jsonl"
            trial = HERE / f"{m}-edit.jsonl"
            ref = self.report["models"][m]
            self.invoke("score", base, "--against", base, "--guard")
            with tempfile.TemporaryDirectory() as d:
                html = Path(d) / "inspect.html"
                args = (
                    "score",
                    trial,
                    "--against",
                    base,
                    "--save",
                    html,
                    "--guard",
                    "--json",
                )
                s = json.loads(self.invoke(*args, status=2 if ref["loss"] else 0))
                self.assertEqual(s["against"], {k: ref[k] for k in ("gain", "loss")})
                self.assertEqual(s["items"], ref["edit"]["items"])
                self.assertIn('"study":null', html.read_text())
                self.invoke(*args, status=1)
            self.invoke("score", trial, "--guard", status=1)

    def test_quick_custom(self):
        args = ("--cases", HERE / "example.jsonl", "--quick")
        prompts = imp.lines(self.invoke("prompts", *args).encode())
        self.assertEqual(len(prompts), 3)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "saved"
            f.write_bytes(
                imp.encode(
                    [
                        dict(p, text=letter, finish="stop")
                        for p, letter in zip(prompts, "UYN", strict=True)
                    ]
                )
            )
            s = json.loads(self.invoke("score", f, *args, "--json"))
            self.assertEqual(s["right"], 3)
            self.assertEqual(s["flag"], 0)
            self.invoke("score", f, *args[:-1], status=1)

    def test_reader(self):
        html = self.files["index.html"].decode()
        self.assertNotIn("@@", html)
        data = json.loads(
            html.split('<script id="data" type="application/json">')[1].split(
                "</script>"
            )[0]
        )
        self.assertEqual(data["study"], self.report)
        for row in self.pairs:
            group = data["runs"][row["model"][1:] + "B"]
            for arm, run in zip(imp.ARMS, group, strict=True):
                x = row[arm]
                self.assertEqual(
                    run["answers"][row["id"]],
                    [x[k] for k in ("text", "letter", "meaning", "right", "status")],
                )

    def tamper(self, name, key, value, expected):
        files = self.files.copy()
        del files["manifest.json"]
        rows = imp.lines(files[name])
        rows[0][key] = value
        files[name] = imp.encode(rows)
        files["manifest.json"] = release_press.hashes(files)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "wrong.zip"
            f.write_bytes(release_press.archive(files))
            self.assertIn(expected, self.invoke(archive=f, status=1))

    def test_false_meaning(self):
        self.tamper("pairs.jsonl", "codes", "UYN", "Changed pair")

    def test_position(self):
        self.tamper("pairs.jsonl", "slot", 1, "Mismatched batch")

    def test_different_control(self):
        self.tamper("controls.jsonl", "ids", [500], "Batch differs")

    def test_report(self):
        self.tamper("scores.json", "predictions", {}, "Scores differ")

    def test_receipt(self):
        for name, value, err in (
            ("press.txt", b"x", "Unexpected archive"),
            ("pairs.jsonl", b"[]", "Changed pairs.jsonl"),
        ):
            with tempfile.TemporaryDirectory() as d:
                f = Path(d) / "bad.zip"
                f.write_bytes(release_press.archive({**self.files, name: value}))
                self.assertIn(err, self.invoke(archive=f, status=1))


if __name__ == "__main__":
    unittest.main()
