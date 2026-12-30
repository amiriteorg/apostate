# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the offline checks with python -S -m unittest test_shortlist."""

import copy
import unittest

import prepare
import verify
from search import BM25, candidates, lookup, rank


class ShortlistTests(unittest.TestCase):
    def test_duplicates(self):
        self.assertEqual(
            prepare.exclusions(["F.O.O", "Fo-o", "Café?", "CAFÉ", "ß"], ["foo", "SS"]),
            ["prior", "prior", None, "repeat", "prior"],
        )

    def test_stable_and_fallback(self):
        bounds = [0, 2, 3, 7]
        self.assertEqual(candidates([2, 2, 3], bounds, 2), [0, 1, 3, 4, 5, 6])
        self.assertIsNone(candidates([0, 0, 0], bounds, 1))
        self.assertIsNone(candidates([3, 4, 2], bounds, 3))
        with self.assertRaises(ValueError):
            candidates([1, 1, 1], bounds, 0)
        with self.assertRaises(ValueError):
            candidates([1, 1], bounds, 2)

    def test_selection_does_not_change_word_weights(self):
        index = BM25(["Blue dot", "dots", "blue", "other blue dot"])
        scores = index.score("blue dot")
        self.assertEqual(index.score("blue dot", [0, 3]), [scores[0], scores[3]])

    def test_filename_opening_body_and_fallback(self):
        notes = [
            "House plants",
            "Birds visit often",
            "Meeting notes",
            "Plants and birds",
        ]
        files = ["garden.txt"] * 2 + ["birds.md"] * 2
        find = lookup(notes, sources=files, shortlist=1)
        self.assertEqual(find("birds"), [3])
        self.assertEqual(find("plants"), [0])
        self.assertEqual(find("visit"), [1])
        self.assertEqual(find("absent"), [])
        self.assertEqual(
            lookup(notes, sources=files, shortlist=2)("birds"), lookup(notes)("birds")
        )
        with self.assertRaises(ValueError):
            lookup(notes, shortlist=0, sources=files)
        with self.assertRaises(ValueError):
            lookup(notes, shortlist=1)

    def test_only_selected_rows_reach_vector_search(self):
        class Matrix:
            def __getitem__(self, indices):
                self.rows = indices
                return self

            def __matmul__(self, query):
                return self

            def tolist(self):
                return [0.1, 0.5]

        mat = Matrix()
        _, _, combined = rank("q", BM25(["other", "x", "q"]), mat, None, [0, 2])
        self.assertEqual(mat.rows, [0, 2])
        self.assertEqual(combined, [1, 0])

    def test_exact_paired_counts(self):
        labels = {
            "bounds": list(range(8)),
            "rows": [
                ["a", 6, [6], None],
                ["b", 0, [0], None],
                ["c", 1, [1], None],
                ["d", 0, [], "uncited"],
            ],
            "excluded": [None, None, "prior", None],
        }
        data = {
            "labels": labels,
            "gate": [[7, 0, 1, 2, 3, 4], [0], [2, 0, 1, 2, 3, 4], [0]],
            "runs": {k: [[3], [6], [1], [None]] for k in verify.WIDTH},
        }
        data["runs"]["five"] = [[None], [1], [1], [None]]
        stats = verify.summarize(data, "fresh")["five"]
        self.assertEqual(
            stats,
            {
                "n": 2,
                "retained": 1,
                "comparisons": 12,
                "top1": 1,
                "top5": 1,
                "top10": 1,
                "mrr": 0.5,
                "gained": [1],
                "lost": [0],
                "lost_at_gate": 1,
            },
        )
        self.assertEqual(verify.summarize(data, "complete")["five"]["n"], 3)
        self.assertEqual(verify.interval(labels, stats), [-1.0, 1.0])


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = verify.load()

    def test_export(self):
        rows = list(verify.records(self.data))
        self.assertEqual(len(rows), 1005)
        fresh = [r for r in rows if r["primary"]]
        self.assertEqual(len(fresh), 782)
        for key in verify.WIDTH:
            self.assertEqual(
                sum(verify.hit(r[key + "_rank"], 5) for r in fresh),
                self.data["summary"]["fresh"][key]["top5"],
            )
        for r in fresh:
            self.assertEqual(
                r["source"] in r["shortlist"][:5], r["five_rank"] is not None
            )

    def test_bad_evidence(self):
        data = copy.deepcopy(self.data)
        data["labels"]["excluded"][0] = "invalid"
        with self.assertRaisesRegex(ValueError, "exclusions"):
            verify.audit(data)

    def test_bad_rank(self):
        data = copy.deepcopy(self.data)
        data["runs"]["all"][0][0] = 0
        with self.assertRaisesRegex(ValueError, "rank"):
            verify.audit(data)

    def test_bad_selection(self):
        data = copy.deepcopy(self.data)
        row = next(i for i, gate in enumerate(data["gate"]) if gate[0] > 5)
        data["runs"]["five"][row][1] = data["labels"]["bounds"][
            data["labels"]["rows"][row][1]
        ]
        with self.assertRaisesRegex(ValueError, "outside shortlist"):
            verify.audit(data)

    def test_bad_decision(self):
        data = copy.deepcopy(self.data)
        data["passed"] = not data["passed"]
        with self.assertRaisesRegex(ValueError, "passed"):
            verify.audit(data)
