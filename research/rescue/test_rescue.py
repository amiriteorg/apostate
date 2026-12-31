# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the last-slot rule and a complete public replay using only the standard library."""

import copy
import unittest

import inputs
import verify
from search import BM25, lookup, outside_match, rank, reserve


class SearchTests(unittest.TestCase):
    def test_global_winner_only(self):
        self.assertIsNone(outside_match([3, 2, 1], [0, 2]))
        self.assertIsNone(outside_match([0.0, 0.0, 0.0], [1, 2]))
        self.assertIsNone(outside_match([1, 2], None))
        self.assertEqual(outside_match([4, 4, 0], [1, 2]), 0)

    def test_limit(self):
        before = [1, 4, 6, 9, 10, 11]
        self.assertEqual(reserve(before, 5, 0), [1, 4, 6, 9, 0])
        self.assertEqual(reserve(before, 6, 3), [1, 4, 6, 9, 10, 3])
        self.assertEqual(reserve(before, 5, None), before[:5])
        self.assertEqual(reserve([], 5, 3), [3])
        self.assertEqual(before, [1, 4, 6, 9, 10, 11])

    def test_search(self):
        texts = ["orchard"] * 5 + ["notes", "pear pear pear"]
        paths = [str(i) for i in [1, 2, 3, 4, 5, 6, 6]]
        plain = lookup(texts, sources=paths, shortlist=5)
        trial = lookup(texts, sources=paths, shortlist=5, outside=True)
        self.assertEqual(plain("orchard pear"), [0, 1, 2, 3, 4])
        self.assertEqual(trial("orchard pear", details=True), ([0, 1, 2, 3, 6], 6))
        self.assertEqual(trial("orchard pear", 2), [0, 6])
        self.assertEqual(trial("pear", details=True), ([6], None))
        self.assertEqual(trial("missing"), [])
        self.assertEqual(trial("orchard"), plain("orchard"))
        with self.assertRaises(ValueError):
            trial("orchard", 1)
        with self.assertRaises(ValueError):
            lookup(texts, outside=True)

    def test_word_statistics_unchanged(self):
        index = BM25(["rare fruit", "fruit", "fruit", "tree"])
        ids = [0, 3]
        self.assertEqual(
            rank("fruit", index, ids=ids),
            rank("fruit", index, ids=ids, global_scores=index.score("fruit")),
        )

    def test_independent_inputs(self):
        self.assertEqual(
            inputs.prepare.exclusions(["A!", "W", "a", "Z", "w"], ["A"]),
            ["prior", None, "prior", None, "repeat"],
        )

    def test_extra_needs_no_embedding(self):
        class Vectors:
            def __init__(self):
                self.visits = []

            def __getitem__(self, indices):
                self.visits.extend(indices)
                return self

            def __matmul__(self, query):
                return self

            def tolist(self):
                return [0.1, 0.2]

        scores = [4.0, 0.0, 2.0]
        ids = [1, 2]
        vectors = Vectors()
        _, _, ranking = rank("q", True, vectors, None, ids, global_scores=scores)
        self.assertEqual(
            reserve([ids[j] for j in ranking], 2, outside_match(scores, ids)), [2, 0]
        )
        self.assertEqual(vectors.visits, [1, 2])


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = verify.load("replay")

    def test_known_comparison(self):
        stats = self.data["summary"]["fresh"]
        self.assertEqual(
            (stats["n"], stats["all"], stats["swap"]["before"]), (782, 198, 235)
        )
        self.assertEqual(len(stats["missed"]), 27)
        self.assertEqual(stats["swap"]["recovered"], [224, 789, 821])

    def test_tampering(self):
        for key in ["outside", "swap", "words", "gate"]:
            r = copy.deepcopy(self.data)
            if key == "outside":
                r["runs"][36][key] = None
            else:
                r["runs"][36][key][0] = -1
            with self.assertRaises(ValueError):
                verify.audit(r, "replay")

    def test_counts(self):
        rows = list(verify.records(self.data))
        for mode, (original, n) in verify.METHODS.items():
            hits = [
                r for r in rows if r["eligible"] and set(r[mode]) & set(r["evidence"])
            ]
            self.assertEqual(len(hits), self.data["summary"]["fresh"][mode]["after"])
            for row in rows:
                self.assertEqual(row[mode][: n - 1], row[original][: n - 1])

    def test_bootstrap(self):
        labels = {
            "rows": [[str(i), owner, [1], None] for i, owner in enumerate([0, 0, 1])],
            "excluded": [None] * 3,
        }
        self.assertEqual(
            verify.interval(labels, {"gained": [0, 1], "lost": [2]}), [-1.0, 1.0]
        )

    def test_wrong_score(self):
        data = copy.deepcopy(self.data)
        data["summary"]["fresh"]["swap"]["after"] += 1
        with self.assertRaisesRegex(ValueError, "summary"):
            verify.audit(data, "replay")
