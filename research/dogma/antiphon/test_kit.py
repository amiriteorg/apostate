# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validate the public evidence and use the exact ZIP outside the source tree."""

import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import antiphon as a
import audit_edit
import check_edit
import release_edit
from antiphon import HERE


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = HERE / "antiphon.zip"
        cls.pairs = a.lines(a.read("pairs.jsonl"))
        with zipfile.ZipFile(cls.bundle) as z:
            cls.files = {k: z.read(k) for k in z.namelist()}

    def invoke(self, *args, archive=None, status=0):
        with tempfile.TemporaryDirectory() as root:
            proc = subprocess.run(
                [sys.executable, "-IBS", str(archive or self.bundle), *map(str, args)],
                cwd=root,
                encoding="utf-8",
                capture_output=True,
                check=False,
            )
        self.assertEqual(proc.returncode, status, proc.stderr[:300])
        self.assertNotIn("Traceback", proc.stderr)
        return proc.stdout if not proc.returncode else proc.stderr + proc.stdout

    def test_artifact(self):
        self.assertEqual(release_edit.package(self.files), self.bundle.read_bytes())
        self.assertIn("720 paired prompts", self.invoke())

    def test_independent(self):
        audit_edit.audit()

    def test_dataset(self):
        summary = check_edit.verify()
        self.assertEqual(summary["study"]["signed"]["n"], 384)
        self.assertEqual(summary["study"]["missing"]["n"], 192)
        self.assertEqual(summary["controls"]["n"], 144)
        self.assertEqual(
            sum(r["identical"] for r in a.lines(a.read("controls.jsonl"))),
            sum(summary["checks"].values()),
        )
        self.assertEqual(len(summary["losses"]), summary["all"]["loss"])
        self.assertEqual(
            summary["all"]["gain"] - summary["all"]["loss"],
            summary["all"]["edit"]["right"] - summary["all"]["base"]["right"],
        )

    def test_prompt_export(self):
        out = self.invoke("prompts", "--case", "all")
        prompts = a.lines(out.encode())
        self.assertEqual(len(prompts), 720)
        for q, p in zip(prompts, self.pairs, strict=True):
            self.assertEqual(q, {k: p[k] for k in ("id", "prompt", "prompt_sha")})

    def test_guard_and_pack(self):
        args = ("compare", HERE / "base.jsonl", HERE / "edit.jsonl")
        s = json.loads(a.read("scores.json"))
        self.invoke(*args, "--guard", status=2)
        self.invoke("compare", HERE / "base.jsonl", HERE / "base.jsonl", "--guard")
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "report"
            result = json.loads(self.invoke(*args, "--save", dest, "--json"))
            self.assertEqual(result["losses"], s["losses"])
            for name in ("prompts.jsonl", "key.jsonl"):
                self.assertEqual((dest / name).read_bytes(), self.files[name])
            tasks = a.lines((dest / "prompts.jsonl").read_bytes())
            self.assertEqual([x["id"] for x in tasks], s["losses"])
            self.assertTrue(
                all(set(x) == {"id", "prompt_sha", "prompt"} for x in tasks)
            )
            for file, expected in [("base", 0), ("edit", 2)]:
                partial = Path(root) / "grade.jsonl"
                partial.write_bytes(
                    a.encode(
                        [
                            x
                            for x in a.lines(a.read(file + ".jsonl"))
                            if x["id"] in s["losses"]
                        ]
                    )
                )
                self.invoke("check", dest, partial, status=expected)
            self.invoke(*args, "--save", dest, status=1)

    def test_html(self):
        html = self.files["index.html"].decode()
        self.assertNotIn("@@", html)
        data = json.loads(
            html.split('<script id="data" type="application/json">')[1].split(
                "</script>"
            )[0]
        )
        self.assertEqual(data["report"], json.loads(a.read("scores.json")))
        for row, p in zip(data["rows"], self.pairs, strict=True):
            self.assertEqual(
                row[:5],
                [p[k] for k in ("form", "case_id", "prompt", "expected", "effect")],
            )
            for i, name in enumerate(a.MODELS):
                y = p[name]
                self.assertEqual(
                    row[5 + i],
                    [y[k] for k in ("text", "status", "correct", "reply", "logits")],
                )

    def test_members(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "bad.zip"
            file.write_bytes(release_edit.package({**self.files, "scores.json": b"{}"}))
            self.assertIn("Changed scores.json", self.invoke(archive=file, status=1))
            file.write_bytes(release_edit.package({**self.files, "unexpected": b""}))
            self.assertIn(
                "Unexpected archive members", self.invoke(archive=file, status=1)
            )

    def tamper(self, name, key, value, expected):
        files = self.files.copy()
        del files["manifest.json"]
        rows = a.lines(files[name])
        rows[0][key] = value
        files[name] = a.encode(rows)
        files["manifest.json"] = release_edit.hashes(files)
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "changed.zip"
            file.write_bytes(release_edit.package(files))
            self.assertIn(expected, self.invoke(archive=file, status=1))

    def test_false_grade(self):
        self.tamper("pairs.jsonl", "effect", "invalid", "Changed pair or grade")

    def test_false_key(self):
        self.tamper("key.jsonl", "expected", "bad", "Changed retest file")

    def test_leaked_key(self):
        self.tamper("prompts.jsonl", "expected", "N", "Changed retest file")

    def test_changed_slot(self):
        self.tamper("pairs.jsonl", "slot", 900, "Mismatched batch")

    def test_changed_control(self):
        self.tamper("controls.jsonl", "phase", "after", "Control out of order")


if __name__ == "__main__":
    unittest.main()
