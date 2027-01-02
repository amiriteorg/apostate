# SPDX-License-Identifier: AGPL-3.0-or-later
"""Challenge the released ZIP and recompute grades from its output text."""

import json
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from statistics import median

import check_exam
import check_replication
import examen as ex
import release_exam


class Kit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = ex.HERE / "examen.zip"
        with zipfile.ZipFile(cls.bundle) as z:
            cls.files = {k: z.read(k) for k in z.namelist()}
        cls.records = ex.lines(cls.files["results.jsonl"])
        cls.controls = ex.lines(cls.files["controls.jsonl"])
        cls.balances = ex.lines(cls.files["balances.jsonl"])
        cls.report = json.loads(cls.files["scores.json"])

    def invoke(self, *args, archive=None, status=0):
        with tempfile.TemporaryDirectory() as root:
            proc = subprocess.run(
                [sys.executable, "-IBS", str(archive or self.bundle), *map(str, args)],
                cwd=root,
                text=True,
                capture_output=True,
                timeout=30,
                check=False,
            )
        self.assertEqual(proc.returncode, status, proc.stderr[:500])
        return proc.stdout if not status else proc.stderr

    def test_isolated(self):
        result = self.invoke()
        self.assertIn("80/80", result)
        self.assertIn("20/20 matched", result)
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(self.bundle) as z:
                z.extractall(tmp)
            proc = subprocess.run(
                [sys.executable, "-BS", "trial.py"],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            self.assertEqual(proc.stdout, result)

    def test_live_cli_paths(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root)
            for name in ex.ARMS:
                rows = self.invoke("example", name)
                self.assertEqual(len(rows.splitlines()), 80)
                (dest / name).write_text(rows, encoding="utf-8")
            report = dest / "check.html"
            res = self.invoke(
                "score", dest / "mlp", "--against", dest / "base", "--html", report
            )
            mlp = self.report["runs"]["mlp"]["all"]
            self.assertIn(f"{mlp['correct']}/80", res)
            self.assertIn(f"{mlp['both']}/40", res)
            self.assertIn("Reference", report.read_text(encoding="utf-8"))
            self.assertIn(
                "new report",
                self.invoke("score", dest / "full", "--html", report, status=1),
            )
            self.invoke("score", dest / "full", "--seed", 99, status=1)
            self.invoke("run", "local", dest / "base", status=1)
            self.invoke(
                "run",
                "model",
                dest / "old",
                "--against",
                dest / "mlp",
                "--seed",
                99,
                status=1,
            )
            self.assertFalse((dest / "old").exists())

    def test_blind_export(self):
        rows = ex.lines(self.invoke("prompts").encode())
        self.assertEqual(len(rows), 80)
        for q, r in zip(rows, self.records, strict=True):
            self.assertEqual(set(q), {"id", "prompt", "prompt_sha"})
            self.assertTrue(all(r[k] == v for k, v in q.items()))
        alt = ex.lines(self.invoke("prompts", "--seed", "101").encode())
        self.assertTrue(
            {q["prompt"] for q in rows}.isdisjoint(q["prompt"] for q in alt)
        )
        self.assertEqual(len(alt), 80)

    def test_independent_comparison(self):
        for task in ("all", *ex.TASKS):
            group = [r for r in self.records if task == "all" or r["task"] == task]
            passed = {}
            both = {}
            for arm in ex.ARMS:
                report = self.report["runs"][arm][task]
                correct = set()
                margins = []
                for r in group:
                    out = r[arm]
                    success = (
                        out["finish"] == "stop" and out["text"].strip() == r["expected"]
                    )
                    self.assertEqual(success, out["right"])
                    if success:
                        correct.add(r["id"])
                    scores = dict(zip("0123456789", out["digits"], strict=True))
                    expected = scores.pop(r["expected"])
                    self.assertEqual(out["margin"], expected - max(scores.values()))
                    margins.append(abs(out["margin"] - r["base"]["margin"]))
                passed[arm] = correct
                both[arm] = {
                    r["pair"]
                    for r in group
                    if {r["pair"] + "-a", r["pair"] + "-b"} <= correct
                }
                self.assertEqual(len(correct), report["correct"])
                self.assertEqual(len(both[arm]), report["both"])
                self.assertEqual(set(report["gains"]), correct - passed["base"])
                self.assertEqual(set(report["losses"]), passed["base"] - correct)
                self.assertEqual(set(report["pair_gains"]), both[arm] - both["base"])
                self.assertEqual(set(report["pair_losses"]), both["base"] - both[arm])
                self.assertEqual(median(margins), report["movement"])

    def test_switch_off(self):
        self.assertEqual(len(self.controls), 80)
        for r, c in zip(self.records, self.controls, strict=True):
            self.assertTrue(c["exact"])
            self.assertEqual(c["differences"], "")
            for key in ("id", "prompt_sha", "tokens", "input", "slot", "width"):
                self.assertEqual(r[key], c[key])
            for key in ("ids", "text", "digits", "top", "log_z", "finish"):
                self.assertEqual(r["base"][key], c[key])

    def test_independent_followup(self):
        self.assertEqual(len(self.balances), 20)
        counts = {
            "valid": 0,
            "units": 0,
            "exact": 0,
            "end78": 0,
            "baseline": 0,
            "gains": 0,
            "losses": 0,
        }
        for row, orig in zip(self.balances, self.records[:20], strict=True):
            self.assertEqual(row["base"], row["repeat"])
            self.assertEqual(row["base"]["text"], orig["base"]["text"])
            values = list(map(int, re.findall(r"\d+", orig["prompt"])))
            total = str(sum(values[::2]) - sum(values[1::2]))
            self.assertEqual(total, row["expected"])
            self.assertEqual(total[-1], orig["expected"])
            text = row["whole"]["text"].strip()
            valid = (
                len(text) == 2
                and text.isascii()
                and text.isdecimal()
                and row["whole"]["finish"] == "stop"
            )
            counts["valid"] += valid
            counts["exact"] += valid and text == total
            counts["end78"] += valid and text[-1] in "78"
            after = valid and text[-1] == total[-1]
            before = orig["base"]["right"]
            counts["units"] += after
            counts["baseline"] += before
            counts["gains"] += after and not before
            counts["losses"] += before and not after
            self.assertEqual(after, row["units_right"])
        for k, v in counts.items():
            self.assertEqual(self.report["balance_followup"][k], v)

    def test_reject_edited_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.zip"
            for name in (
                "scores.json",
                "results.jsonl",
                "balances.jsonl",
                "replication.jsonl",
                "replication-scores.json",
                "controls.jsonl",
                "evidence.json",
                "inputs.json",
            ):
                files = {**self.files, name: self.files[name] + b" "}
                path.write_bytes(release_exam.archive(files))
                self.assertIn("Changed " + name, self.invoke(archive=path, status=1))
            # Rehashing the edited result should still fail during recomputation.
            data = {k: v for k, v in self.files.items() if k != "manifest.json"}
            scores = json.loads(data["scores.json"])
            scores["runs"]["mlp"]["all"]["correct"] += 1
            data["scores.json"] = ex.encode([scores])
            data["manifest.json"] = release_exam.hashes(data)
            path.write_bytes(release_exam.archive(data))
            self.assertIn("Changed results", self.invoke(archive=path, status=1))

    def test_replication(self):
        rows = ex.lines(self.files["replication.jsonl"])
        scores = json.loads(self.files["replication-scores.json"])
        self.assertEqual(len(rows), 20)
        old = {r["prompt"] for r in self.records + ex.panel(101)}
        left, right, full, direct, both = [], [], [], [], []
        for r in rows:
            self.assertNotIn(r["prompt"], old)
            p = r["prompt"].splitlines()[0]
            self.assertEqual(p, r["whole_prompt"].splitlines()[0])
            a, b, c, d = map(int, re.findall(r"\d+", p))
            total = str(a - b + c - d)
            self.assertEqual(total, r["amount"])
            self.assertEqual(total[-1], r["expected"])
            for kind, key, values in (
                ("direct", "prompt", direct),
                ("whole", "whole_prompt", both),
            ):
                raw = r[kind]
                self.assertEqual(ex.sha(r[key].encode()), raw["prompt_sha"])
                text = raw["text"].strip()
                length = 1 if kind == "direct" else 2
                valid = (
                    raw["finish"] == "stop"
                    and len(text) == length
                    and text.isascii()
                    and text.isdecimal()
                )
                values.append(text if valid else "")
            left.append(direct[-1] == total[-1])
            right.append(both[-1].endswith(total[-1]))
            full.append(both[-1] == total)
            self.assertEqual(
                (left[-1], right[-1], full[-1]),
                (r["direct_right"], r["units_right"], r["exact"]),
            )
        for name, values in (("baseline", left), ("units", right), ("exact", full)):
            self.assertEqual(sum(values), scores[name])
        for key, valid, hits in (("direct", direct, left), ("whole", both, right)):
            self.assertEqual(scores["valid_" + key], len(list(filter(bool, valid))))
            self.assertEqual(
                scores[key + "_pairs"],
                sum(a and b for a, b in zip(hits[::2], hits[1::2], strict=True)),
            )
        self.assertEqual(scores["direct78"], sum(s in ("7", "8") for s in direct))
        ends = sum(s.endswith(("7", "8")) for s in both)
        self.assertEqual(ends, scores["end78"])
        self.assertEqual(
            scores["prediction"], sum(right) >= sum(left) + 4 and ends < 15
        )
        self.assertEqual(scores, check_replication.verify())

    def test_reject_swapped_format(self):
        rows = ex.lines(self.files["replication.jsonl"])
        pieces = json.loads(self.files["replication-scores.json"])["pieces"]
        swapped = {
            "direct1702": [r["whole"] for r in rows],
            "full1702": [r["direct"] for r in rows],
        }
        with self.assertRaisesRegex(ValueError, "Changed prompt"):
            check_replication.build(swapped, pieces)

    def test_bad_positions(self):
        batches = check_exam.restore(self.records, self.controls)
        extra = {a: [r[a] for r in self.balances] for a in ("repeat", "whole")}
        pieces = json.loads(self.files["evidence.json"])["pieces"]
        batches["base", "balance"][0]["slot"] = 1
        with self.assertRaises(ValueError):
            check_exam.build(batches, pieces, extra)


if __name__ == "__main__":
    unittest.main()
