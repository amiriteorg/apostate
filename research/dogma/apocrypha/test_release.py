# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the actual download without site packages and check the published evidence."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import local
import panel as p
import records as r
import release

import reversal


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (p.HERE / "apocrypha.zip").read_bytes()
        with zipfile.ZipFile(io.BytesIO(cls.raw)) as f:
            cls.files = {k: f.read(k) for k in f.namelist()}

    def cli(self, *args, files=None, success=True):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("qwen.jsonl", "dissent.jsonl"):
                (root / name).write_bytes(self.files[name])
            (root / "kit.zip").write_bytes(
                self.raw if files is None else release.package(files)
            )
            run = subprocess.run(
                [sys.executable, "-IBS", "kit.zip", *args],
                capture_output=True,
                encoding="utf-8",
                cwd=d,
                timeout=30,
                check=False,
            )
            self.assertEqual(run.returncode == 0, success, run.stderr)
            if not success:
                self.assertIn("Could not check Apocrypha", run.stderr)
            return run.stdout

    def test_self_contained(self):
        self.assertIn("1,104 replies and 2,592 block transfers", self.cli())
        self.assertEqual(
            set(self.files),
            {
                *release.KIT,
                "index.html",
                "COPYING",
                "manifest.json",
                "qwen.jsonl",
                "dissent.jsonl",
            },
        )
        self.assertEqual(release.package(self.files), self.raw)

    def test_no_answers_in_exports(self):
        rows = [
            json.loads(line)
            for line in self.cli("prompts", "--scene", "sermon").splitlines()
        ]
        self.assertEqual(len(rows), 24)
        self.assertEqual(rows, list(local.prompts("sermon")))
        for x in rows:
            self.assertEqual(set(x), {"id", "prompt", "prompt_sha"})

    def test_examples_reproduce_all_scores(self):
        original = r.read(p.HERE / "scores.json")
        comparison = json.loads(
            self.cli("score", "dissent.jsonl", "--against", "qwen.jsonl", "--json")
        )
        self.assertEqual(comparison.pop("against"), original["edits"]["dissent"])
        self.assertEqual(comparison, original["models"]["dissent"])
        constrained = json.loads(self.cli("assign", "qwen.jsonl", "--json"))
        self.assertEqual(len(constrained["assignments"]), 48)
        self.assertEqual(constrained["metrics"], original["assignment"]["qwen"])

    def test_no_overwriting(self):
        self.cli("run", ".", "qwen.jsonl", success=False)

    def test_paired_prompts(self):
        prompts = [json.loads(x) for x in self.cli("prompts", "--holdout").splitlines()]
        self.assertEqual(len(prompts), 96)
        for a, b in zip(prompts[:48], prompts[48:], strict=True):
            self.assertEqual(a["id"], b["id"])
            self.assertEqual(set(a), {"id", "mode", "prompt", "prompt_sha"})
            self.assertEqual((a["mode"], b["mode"]), ("prose2", "form2"))
            self.assertNotEqual(a["prompt_sha"], b["prompt_sha"])

    def test_damaged_download(self):
        for name in (
            "index.html",
            "pins.json",
            "reversal.jsonl",
            "form_inputs.json",
            "manifest.json",
        ):
            with self.subTest(name=name):
                self.cli(files={**self.files, name: b"{}"}, success=False)

    def test_evidence_after_rehash(self):
        def change(filename, edit):
            files = dict(self.files)
            if filename.endswith(".jsonl"):
                rows = [json.loads(line) for line in files[filename].splitlines()]
                edit(rows[0])
                files[filename] = "".join(p.compact(x) + "\n" for x in rows).encode()
            else:
                value = json.loads(files[filename])
                edit(value)
                files[filename] = (p.compact(value) + "\n").encode()
            receipt = json.loads(files["manifest.json"])
            receipt[filename] = r.sha(files[filename])
            files["manifest.json"] = p.compact(receipt).encode()
            self.cli(files=files, success=False)

        change("answers.jsonl", lambda x: x.update(finish="invalid"))
        change("answers.jsonl", lambda x: x.update(log_z=-1000))
        change("menu.jsonl", lambda x: x.update(input="invalid"))
        change("reversal.jsonl", lambda x: x.update(mode="form"))
        change("blocks.jsonl", lambda x: x.update(block=36))
        change("trace.json", lambda x: x.update(after="no replay"))
        change("scores.json", lambda x: x.update(prefer={}))


class Checks(unittest.TestCase):
    def test_holdout_reproduces_and_rejects_bad_records(self):
        saved = r.read(p.HERE / "scores.json")
        rows = r.lines(p.HERE / "reversal.jsonl")[96:]
        result = local.holdout_scores(
            [{**x, "right": False, "expected": "-"} for x in reversed(rows)]
        )
        self.assertEqual(
            result, {k: saved[k] for k in ("prose2", "form2", "replicated")}
        )
        for update in (
            {"mode": "form2"},
            {"prompt_sha": "bad"},
            {"first": "Y", "logits": [0, 1, 1]},
        ):
            with self.assertRaises((KeyError, ValueError)):
                local.holdout_scores([{**rows[0], **update}, *rows[1:]])

    def test_conversion_keeps_every_fact(self):
        for q, f in zip(reversal.ballots(), reversal.questions("form"), strict=True):
            self.assertEqual({**q, "prompt": f["prompt"]}, f)
            prose = q["prompt"].splitlines()
            table = f["prompt"].splitlines()
            self.assertEqual(prose[:3] + prose[-1:], table[:3] + table[-1:])
            for plain, line in zip(prose[3:-1], table[3:-1], strict=True):
                who, signed, vote = line.split(" | ")
                self.assertEqual(
                    plain,
                    f"{who.split()[-1]} announced a vote {vote[:-1]} the motion. The signed slip belongs to {signed.split()[-1]}.",
                )

    def test_reversal_requires_all_twelve(self):
        rows = []
        for q in reversal.ballots():
            rows.append(
                {
                    **q,
                    "mode": "reversal",
                    "prompt_sha": p.digest(q["prompt"]),
                    "first_right": True,
                    "right": True,
                    "logits": [int(x == q["expected"]) for x in "YNU"],
                }
            )
        full = reversal.outcomes(rows)
        self.assertEqual(len(full["joint"]["both"]), 4)
        self.assertEqual(full["joint"]["signed_right"], 32)
        self.assertEqual(full["joint"]["unknown_right"], 16)
        for row in rows[:3]:
            row["logits"] = [0, 0, 0]
        after = reversal.outcomes(rows)
        self.assertEqual(after["ties"], 1)
        self.assertEqual(len(after["joint"]["both"]), 3)
        self.assertEqual(after["joint"]["signed_right"], 30)
        self.assertEqual(after["joint"]["unknown_right"], 15)
        self.assertFalse(after["prediction"])

    def test_replication_needs_all_three_improvements(self):
        def result(signed, motions, raw):
            return {
                "joint": {"signed_right": signed, "both": list(range(motions))},
                "reply": {"signed_right": raw},
            }

        before = result(16, 1, 10)
        self.assertTrue(reversal.replicated(before, result(24, 3, 11)))
        for candidate in (result(23, 3, 11), result(24, 2, 11), result(24, 3, 10)):
            self.assertFalse(reversal.replicated(before, candidate))

    def test_replication_is_fresh_and_paired(self):
        prose = list(reversal.questions("prose2"))
        fields = list(reversal.questions("form2"))
        original_names = {q["target"] for q in reversal.ballots()}
        self.assertFalse(original_names.intersection(q["target"] for q in prose))
        self.assertEqual(len({q["prompt"] for q in prose + fields}), 96)
        for q, f in zip(prose, fields, strict=True):
            self.assertEqual({**q, "prompt": reversal.tabulate(q["prompt"])}, f)
        with self.assertRaises(ValueError):
            reversal.tabulate("Two unverified claims.")

    def test_no_comparing_different_questions(self):
        rows = r.lines(p.HERE / "qwen.jsonl")
        with self.assertRaises(ValueError):
            local.compare(local.inspect(rows[:24]), local.inspect(rows[24:48]))


if __name__ == "__main__":
    unittest.main()
