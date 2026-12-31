# SPDX-License-Identifier: AGPL-3.0-or-later
import importlib.util
import tempfile
import unittest
from pathlib import Path

from embed import cutoff, decide, project
from records import HERE, cases, records
from verify import audit, load, summary


class Evidence(unittest.TestCase):
    def test_titles(self):
        seen = set()
        for split, n in [("train", 72), ("dev", 12), ("test", 24)]:
            rows = records(split)
            titles = {r["title"] for r in rows}
            self.assertEqual(len(titles), n)
            self.assertFalse(seen & titles)
            seen.update(titles)
            for i in range(0, len(rows), 4):
                self.assertEqual(len({r["value"] for r in rows[i : i + 4]}), 4)
        self.assertEqual(len(cases()), 48)

    def test_scores(self):
        train, data = load()
        s = data["summary"]
        self.assertTrue(s["passed"])
        self.assertEqual((len(s["gained"]), len(s["lost"])), (65, 6))
        for k, a, b, c, d in (
            ("full", 163, 46, 50, 21),
            ("prefix", 160, 47, 46, 9),
            ("embed", 173, 105, 82, 34),
        ):
            self.assertEqual(len(s["scores"][k]["top"]), a)
            self.assertEqual(len(s["scores"][k]["both"]), b)
            for i, lang, expected in ((0, "en", c), (1, "zh", d)):
                t = cutoff(train, lang, k)
                ids = summary(data["runs"][k], t, 96)["both"]
                self.assertEqual(sum(j // 96 == i for j in ids), expected)
        train["thresholds"]["embed"] = 1.1
        with self.assertRaises(ValueError):
            audit(train, data)

    def test_missing(self):
        train, data = load()
        data["runs"]["full"]["other"][0] = 0
        with self.assertRaises(ValueError):
            audit(train, data)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "SHA256SUMS").write_text("")
            with self.assertRaises(ValueError):
                load(path)
        self.assertEqual(decide([0.3, 0.3], 0.3), 0)
        self.assertIsNone(decide([0.2], 0.3))
        for value in ([], [float("nan")]):
            with self.assertRaises(ValueError):
                decide(value, 0.5)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
        "PyTorch optional",
    )
    def test_vectors(self):
        import torch
        from safetensors.torch import load_file

        from train import ranks

        w = load_file(HERE / "embed-128.safetensors")["projection"]
        z = project(torch.eye(1024)[:4], w)
        self.assertEqual(z.shape, (4, 128))
        self.assertTrue(torch.allclose(z.norm(dim=1), torch.ones(4)))
        with self.assertRaises(ValueError):
            project(torch.zeros(1, 1024), w)
        self.assertEqual(ranks(torch.ones(4, 2))["other"], [1, 0, 1, 0])


if __name__ == "__main__":
    unittest.main()
