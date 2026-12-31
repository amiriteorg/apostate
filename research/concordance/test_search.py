# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check decisions without a model download. Test save/load too when PyTorch is present."""

import importlib.util
import itertools
import random
import tempfile
import unittest
from pathlib import Path

from policy import best, calibrate, check_labels, check_rank, paired, same_name
from search import notes, read, save
from study import DATA, verify

from archive import build, digest, people


def brute(ranks, labels):
    choices = []
    for key in ("score", "gap"):
        candidates = {3.0}
        for rank, q in zip(ranks, labels, strict=True):
            for removed in (None, q["line"]):
                a, b = [s for line, s in rank if line != removed][:2]
                candidates.add(a if key == "score" else a - b)
        for t in candidates:
            outcomes = [
                paired(rank, q["line"], {"metric": key, "threshold": t})
                for rank, q in zip(ranks, labels, strict=True)
            ]
            choices.append(
                (
                    sum(x and not y for x, y in outcomes),
                    -sum(y for x, y in outcomes),
                    key == "score",
                    t,
                )
            )
    return max(choices)


class Tests(unittest.TestCase):
    def test_orders_and_ties(self):
        for scores in itertools.product((0.2, 0.3, 0.5), repeat=4):
            ranking = sorted(enumerate(scores, 1), key=lambda x: -x[1])
            for i in range(1, 5):
                a, b = [row for row in ranking if row[0] != i][:2]
                self.assertEqual(
                    best(ranking[:3], i),
                    {"line": a[0], "score": a[1], "gap": a[1] - b[1]},
                )

    def test_cutoffs(self):
        rng = random.Random(71)
        for _ in range(50):
            labels = [{"query": str(i), "line": rng.randrange(1, 6)} for i in range(12)]
            ranks = [
                sorted(
                    [[i, rng.randrange(-4, 5) / 4] for i in range(1, 6)],
                    key=lambda x: -x[1],
                )[:3]
                for q in labels
            ]
            rule = calibrate(ranks, labels, 5)
            self.assertEqual(
                (
                    rule["paired"],
                    -rule["unsupported"],
                    rule["metric"] == "score",
                    rule["threshold"],
                ),
                brute(ranks, labels),
            )

    def test_input(self):
        for line in (0, -1, None, 1.0, True, 4):
            with self.assertRaises(ValueError):
                check_labels([{"query": "a", "line": line}], 3)
        with self.assertRaises(ValueError):
            check_labels([{"query": "a", "line": 1}] * 2, 3)
        for final in ([3, float("nan")], [2, 0.0], [4, 0.0], [3, 0.9]):
            with self.assertRaises(ValueError):
                check_rank([[1, 0.8], [2, 0.7], final], 3)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "n"
            for text in ("", "one\ntwo", "one\n\ntwo", "one\ntwo\ntwo"):
                p.write_text(text)
                with self.assertRaises(ValueError):
                    notes(p)

    def test_name(self):
        names = [[1, "Anne"], [2, "Annette"], [3, "Pääbo"]]
        self.assertTrue(same_name("Annette was born when?", 4, names))
        self.assertFalse(same_name("Annette was born when?", 2, names))
        self.assertTrue(same_name("请问PÄÄBO是哪年出生的？", 5, names))
        self.assertFalse(same_name("Anne and Annette", 1, names))
        self.assertFalse(same_name("Nobody", 3, names))

    def test_archive(self):
        docs, sets = build(people())
        self.assertEqual(digest([docs, sets]), DATA)
        self.assertEqual(len(docs), 1788)
        self.assertEqual([len(s) for s in sets.values()], [3120, 200, 256])
        people_sets = [{(q["line"] - 1) // 2 for q in rows} for rows in sets.values()]
        for a, b in itertools.combinations(people_sets, 2):
            self.assertTrue(a.isdisjoint(b))
        self.assertEqual(len(set.union(*people_sets)), 894)

    def test_score(self):
        result = verify()
        s = result["summary"]
        self.assertEqual(
            [s[k]["local"]["paired"] for k in ("original", "compact", "trained")],
            [242, 174, 251],
        )
        self.assertEqual(s["trained"]["local"]["unsupported"], 4)
        self.assertFalse(s["recommend"])
        self.assertEqual(s["lost"], [52, 54, 60, 62])
        self.assertEqual(len(s["gained"]), 13)
        self.assertEqual(s["trained"]["rule"]["examples"], 200)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
        "PyTorch optional",
    )
    def test_index(self):
        import torch

        docs = ["a", "b", "c"]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "index.safetensors"
            a = torch.eye(3, 1024)
            r = {"metric": "gap", "threshold": 0.2}
            save(p, docs, a, r, "model")
            b, rule = read(p, docs, "model")
            self.assertTrue(torch.equal(a, b))
            self.assertEqual(rule, r)
            with self.assertRaises(ValueError):
                read(p, docs, "other")
            with self.assertRaises(ValueError):
                read(p, list(reversed(docs)), "model")
            with self.assertRaises(FileExistsError):
                save(p, docs, a, r, "model")


if __name__ == "__main__":
    unittest.main()
