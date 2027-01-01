# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cross-check the published evidence without trusting its answer labels."""

import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path

import check_split
import diptych as d
import release_split
import split_adapter as split


class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = d.HERE / "diptych.zip"
        with zipfile.ZipFile(cls.bundle) as z:
            cls.files = {k: z.read(k) for k in z.namelist()}
        cls.rows = d.lines(cls.files["results.jsonl"])
        cls.controls = d.lines(cls.files["controls.jsonl"])
        cls.report = json.loads(cls.files["scores.json"])
        cls.forge = d.HERE.parents[1] / "forge"

    def run_kit(self, *args, archive=None, status=0):
        with tempfile.TemporaryDirectory() as root:
            p = subprocess.run(
                [sys.executable, "-IBS", str(archive or self.bundle), *map(str, args)],
                cwd=root,
                text=True,
                capture_output=True,
                check=False,
                timeout=30,
            )
        self.assertEqual(p.returncode, status, p.stderr[:370])
        return p.stdout if not status else p.stderr

    def test_from_empty_folder(self):
        self.assertIn("54/54", self.run_kit())
        self.assertIn("What did Ruth decide?", self.run_kit("show", "01/modernism-0"))
        self.assertIn("Unknown question", self.run_kit("show", "no", status=1))
        self.assertEqual(self.run_kit("example").encode(), self.files["example.jsonl"])
        report = json.loads(self.run_kit("compare", d.HERE / "example.jsonl"))
        self.assertEqual(report["size"], 180)
        for k in d.ARMS:
            self.assertEqual(
                report["arms"][k]["correct"], sum(r[k]["right"] for r in self.rows)
            )

    def test_extracted_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(self.bundle) as z:
                z.extractall(tmp)
            p = subprocess.run(
                [sys.executable, "-BS", "compare.py"],
                cwd=tmp,
                capture_output=True,
                check=False,
                timeout=30,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn(b"54/54", p.stdout)

    def test_independent_read(self):
        for panel, count in (("original", 162), ("fresh", 18)):
            group = [r for r in self.rows if r["panel"] == panel]
            self.assertEqual(len(group), count)
            for x in group:
                # Decode the printed key and signatures directly from each prompt.
                text = x["prompt"].splitlines()
                self.assertEqual(len(text), 10)
                person = text[5].removeprefix("What did ").removesuffix(" decide?")
                decisions = {
                    line.split(" | ")[1].removeprefix("signed by "): line.split(" | ")[
                        0
                    ].lower()
                    for line in text[3:5]
                }
                target = decisions.get(person, "no signed decision")
                key = dict(line.split(" = ") for line in text[-3:])
                self.assertEqual(key[x["expected"]], target)
                for a in d.ARMS:
                    reply = x[a]
                    self.assertEqual(reply["finish"], "stop")
                    self.assertEqual(key[reply["text"]] == target, reply["right"])
                    self.assertEqual(reply["text"], reply["letter"])
            for a in d.ARMS:
                v = self.report[panel]["arms"][a]
                correct = [x for x in group if x[a]["text"] == x["expected"]]
                self.assertEqual(len(correct), v["correct"])
                self.assertEqual(v["invalid"], 0)
                if panel == "original":
                    counts = Counter(x["item"] for x in correct)
                    self.assertEqual(
                        sorted(k for k, n in counts.items() if n == 9), v["reliable"]
                    )

    def test_each_of_the_21_switches(self):
        changes = [r for r in self.rows[:162] if r["effect"] in ("gain", "loss")]
        self.assertEqual(len(changes), 21)
        for x in changes:
            old = x["base"]["text"]
            new = x["full"]["text"]
            self.assertNotEqual(old, new)
            self.assertIn(x["expected"], (old, new))
            who = [a for a in ("attention", "mlp") if x[a]["text"] == new]
            self.assertEqual(
                x["match"], who[0] if len(who) == 1 else "both" if who else "joint"
            )

            def gap(k, r=x, lo=old, hi=new):
                ls = dict(zip("YNU", r[k]["logits"], strict=True))
                return ls[hi] - ls[lo]

            self.assertEqual(
                x["interaction"],
                (gap("full") - gap("mlp")) - (gap("attention") - gap("base")),
            )

    def test_examples_in_reader(self):
        old = self.rows[:162]

        def correct(r, a):
            return r[a]["text"] == r["expected"]

        self.assertEqual(
            sum(correct(p, "mlp") and not correct(p, "base") for p in old), 7
        )
        self.assertTrue(all(correct(p, "mlp") for p in old if correct(p, "base")))
        only = {
            p["id"]: p["correct"]
            for p in old
            if correct(p, "mlp")
            and all(not correct(p, a) for a in ("base", "attention", "full"))
        }
        self.assertEqual(only, {"00/power-1": 1, "00/bells-2": 1, "22/index-2": 0})
        by_id = {r["id"]: r for r in self.rows}
        for item in ("00/bells-0", "00/canvas-2"):
            q = by_id[item]
            self.assertEqual(q["expected"], "U")
            self.assertEqual([q[k]["text"] for k in d.ARMS], ["U", "U", "U", "N"])
        self.assertEqual(by_id["00/canvas-2"]["panel"], "fresh")
        for item in only:
            self.assertIn(f"#answer/{item}/mlp".encode(), self.files["index.html"])

    def test_all_controls(self):
        self.assertEqual(
            Counter(x["phase"] for x in self.controls),
            {"before": 18, "after": 18, "rejoined": 18},
        )
        old = {p["id"]: p for p in d.prior()}
        for r in self.controls:
            expected = old[r["id"]]["edit" if r["phase"] == "rejoined" else "base"]
            for key in ("ids", "text", "finish", "first", "logits", "log_z"):
                self.assertEqual(expected[key], r[key])
            self.assertTrue(r["exact"])

    def test_split_join_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = self.forge / "q27"
            parts = root / "components"
            self.run_kit("split", original, parts)
            self.run_kit("verify", parts)
            self.run_kit("join", parts, root / "whole")
            self.assertEqual(split.read(root / "whole"), split.read(original))
            self.run_kit("split", original, parts, status=1)
            for k in ("attention", "mlp"):
                self.assertEqual(
                    split.read(parts / k), split.read(self.forge / "diptych" / k)
                )
            weights = parts / "mlp" / split.WEIGHTS
            b = weights.read_bytes()
            weights.write_bytes(b[:-1] + bytes([b[-1] ^ 1]))
            self.run_kit("join", parts, root / "bad", status=1)
            self.assertFalse((root / "bad").exists())

    def test_modified_grades_and_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = self.files.copy()
            z = Path(tmp) / "broken.zip"
            for name in (
                "scores.json",
                "results.jsonl",
                "controls.jsonl",
                "receipts.json",
            ):
                files = {**self.files, name: self.files[name] + b" "}
                z.write_bytes(release_split.archive(files))
                self.assertIn("Changed " + name, self.run_kit(archive=z, status=1))
            report = json.loads(files["scores.json"])
            report["original"]["arms"]["mlp"]["correct"] += 1
            base = {k: v for k, v in self.files.items() if k != "manifest.json"}
            base["scores.json"] = d.encode([report])
            base["manifest.json"] = release_split.hashes(base)
            z.write_bytes(release_split.archive(base))
            self.assertIn("Changed evidence", self.run_kit(archive=z, status=1))

    def test_missing_batch(self):
        data = check_split.restore(self.rows, self.controls)
        del data["mlp", "01"]
        with self.assertRaises(ValueError):
            check_split.build(data)


if __name__ == "__main__":
    unittest.main()
