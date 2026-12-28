# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import diagnose as d
import progress


class Diagnosis(unittest.TestCase):
    def setUp(self):
        self.items, self.rows, self.q = d.inputs()
        self.ideal = [
            r[3]
            for order in range(3)
            for h in range(3)
            for r in self.rows[order * 24 : order * 24 + 24]
        ]
        self.ideal.extend(
            [str(v) for _ in range(2) for x in self.items for v in x["values"]]
        )

    def test_prompts(self):
        self.assertEqual(
            d.fingerprint(self.q),
            "8cc7c429a5bcd94463eb3dc15ad86ef7ac25c874ff0fb0b08f8da9901999d64d",
        )
        for i in range(24):
            self.assertEqual(self.rows[i][3], self.rows[i + 24][3])
            self.assertEqual(self.rows[i][3], self.rows[i + 48][3])
            self.assertNotEqual(self.rows[i][3], self.rows[i ^ 1][3])
            self.assertNotIn("Run ", self.q[i + 144])
            self.assertNotIn("Claim", self.q[i + 216])
            self.assertIn("run " + "AB"[i % 2], self.q[i + 216])
            direct = self.q[i].splitlines()
            direct[1:3] = direct[2:0:-1]
            self.assertEqual(direct, self.q[i + 72].splitlines())
        self.assertEqual(self.ideal[:24:2].count("TRUE"), 6)
        self.assertEqual(sum(it["values"][0] > it["values"][1] for it in self.items), 6)

    def test_separate_errors(self):
        answers = self.ideal.copy()
        stats = d.scores(self.items, answers)
        for k, n in (
            ("read", 48),
            ("single", 72),
            ("both", 144),
            ("robust_both", 48),
            ("robust_single", 24),
        ):
            self.assertEqual(len(stats[k]), n)
        self.assertFalse(stats["gained"] + stats["lost"] + stats["agreed_wrong"])
        answers[0] = "TRUE because"
        answers[1] = "TRUE"
        answers[217] = "17"
        answers[50] = "FALSE" if self.ideal[50] == "TRUE" else "TRUE"
        answers[147] = "INVALID"
        result = d.scores(self.items, answers)
        self.assertEqual(result["gained"], [1, 2, 51])
        self.assertEqual(result["both_missed_controls_right"], [1, 51])
        self.assertEqual(result["lost"], [4, 76])
        self.assertEqual(result["invalid_both"], [1])
        self.assertEqual(result["agreed_wrong"], [51])
        with self.assertRaises(ValueError):
            d.scores(self.items, answers[:-1])


class Resume(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "run"
        self.spec = {"compute": {"batch_size": 2}, "experiment": "a"}

    def start(self, resume=True):
        return progress.Batches(self.folder, self.spec, 2, resume)

    def test_resume(self):
        job = self.start(False)
        job.store(["1", "2"], {"a": 1})
        job.finish({})
        self.assertFalse((self.folder / "run.json").exists())
        with self.assertRaises(FileExistsError):
            self.start(False)
        with self.assertRaises(ValueError):
            progress.Batches(self.folder, dict(self.spec, experiment="b"), 2, True)
        job = self.start()
        self.assertEqual(job.start, 1)
        with self.assertRaises(ValueError):
            job.store(["3", "4"], {"a": 2})
        job.store(["3", "4"], {"a": 1})
        self.start().finish({})
        self.assertEqual(d.read(self.folder / "run.json")["replies"], list("1234"))
        self.assertEqual(d.read(self.folder / "usage.json")["loads"], [1, 2])
        with self.assertRaises(ValueError):
            self.start()

    def test_invalid_or_damaged_batch(self):
        job = self.start(False)
        with self.assertRaises(ValueError):
            job.store(["short"], {})
        job.store(["A", "B"], {})
        path = self.folder / "batch-0001.json"
        with self.assertRaises(FileExistsError):
            progress.publish(path, {})
        data = d.read(path)
        data["data"]["replies"][0] = "X"
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            self.start()

    def test_missing_batch(self):
        job = self.start(False)
        for _ in range(2):
            job.store(["yes", "no"], {})
        (self.folder / "batch-0001.json").unlink()
        with self.assertRaises(ValueError):
            self.start()
