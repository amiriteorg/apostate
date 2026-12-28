# SPDX-License-Identifier: AGPL-3.0-or-later
import math
import unittest

import missing as m
import rerank as r


class MissingEvidenceTests(unittest.TestCase):
    def setUp(self):
        topics, claims, docs = m.corpus()
        self.data = {
            **m.identity(topics),
            "cosine": [[0.0] * len(docs) for _ in range(len(claims) * 2)],
        }

    def test_removal_before_cutoff_and_no_answer_hints(self):
        study = m.prepare(self.data)
        self.assertEqual(len(study.gold), 48)
        self.assertEqual(len(study.docs), 60)
        first = study.topics[0]
        ids = [study.docs.index(row[0]) for row in first["accounts"]] + [
            study.docs.index(first["distractor"])
        ]
        for i, j in enumerate(ids):
            self.data["cosine"][0][j] = 1 - i / 10
        study = m.prepare(self.data)
        self.assertEqual(study.hits["present"][0], ids[:3])
        self.assertEqual(study.hits["removed"][0], ids[1:4])
        self.assertEqual(study.hits["off_topic"][0][0], ids[-1])
        self.assertEqual(study.gold[:4], [ids[0], ids[1], ids[1], ids[0]])
        self.assertNotIn(first["accounts"][0][1], study.questions[0])
        self.assertEqual(study.questions, r.model_questions(self.data))
        self.assertEqual(len(set(study.questions)), len(study.pairs))
        for (i, j), q in zip(study.pairs, study.questions, strict=True):
            self.assertTrue(
                q.startswith(
                    f"Facts: {study.docs[j]}\nClaim: {study.claims[i]}\nUsing only"
                )
            )

    def test_reject_different_inputs_and_incomplete_matrix(self):
        with self.assertRaisesRegex(ValueError, "Different"):
            m.prepare({**self.data, "inputs": "other"})
        with self.assertRaisesRegex(ValueError, "finite"):
            m.prepare({**self.data, "cosine": self.data["cosine"][:-1]})
        self.data["cosine"][0][0] = 42
        with self.assertRaisesRegex(ValueError, "cosine"):
            m.prepare(self.data)

    def test_threshold_is_strict_and_two_way(self):
        high = {5: math.log(0.83), 6: math.log(0.2)}
        low = {5: math.log(0.48), 6: math.log(0.05)}
        tie = {5: math.log(0.8), 7: math.log(0.8)}
        self.assertEqual(r.pick(high, 0.5, high)[0], 5)
        self.assertEqual(r.pick(high, None, low)[0], 5)
        for args in [
            (high, 0.5, low),
            (low, 0.5, high),
            ({2: math.log(0.5)}, 0.5, None),
            (tie, None, None),
            (high, None, tie),
            (high, None, {9: -0.01}),
        ]:
            self.assertIsNone(r.pick(*args)[0])
        for bad in (math.nan, -0.01, 1.01):
            with self.assertRaises(ValueError):
                r.pick(high, bad)

    def test_threshold_tracks_counterexample_cost(self):
        gold = [0, 1, 1, 0]
        present = [{0: -0.01}, {1: -1.0}, {1: -0.01}, {0: -0.01}]
        missing = [{4: -1.0}] * 4
        stats = m.assess(
            gold, {"present": present, "removed": missing, "off_topic": missing}
        )
        self.assertEqual(stats["rank"]["correct"], [1, 2, 3, 4])
        self.assertEqual(stats["rank"]["false_removed"], [1, 2, 3, 4])
        self.assertEqual(stats["majority"]["switches"], [1, 3, 4])
        self.assertEqual(stats["both"]["switches"], [1, 4])
        self.assertEqual(stats["both"]["lost_against"], [2])
        self.assertFalse(stats["both"]["passes"])
        present[1] = {1: -0.01}
        stats = m.assess(
            gold, {"present": present, "removed": missing, "off_topic": missing}
        )
        self.assertTrue(stats["both"]["passes"])
        self.assertEqual(stats["both"]["complete_topics"], [1])

    def test_equivalent_wordings_must_share_a_winner(self):
        rows = [{0: -0.02}, {1: -0.01}, {0: -0.01}, {0: -0.7}]
        self.assertEqual(m.decisions(rows, None, True), [0, None, None, 0])
        self.assertEqual(m.decisions(rows, 0.5, True), [None] * 4)
