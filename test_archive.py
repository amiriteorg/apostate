# SPDX-License-Identifier: AGPL-3.0-or-later
import math
import unittest
from unittest.mock import patch

import archive as a
import rerank as r


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.book, claims, docs = a.corpus()
        self.data = {
            **a.identity(self.book),
            "cosine": [[0.0] * len(docs) for _ in claims],
        }

    def test_bad_keys_or_excerpt(self):
        q = self.book["questions"][0]
        with patch.object(r, "read", return_value=self.book):
            q["proof"][1] = "README.md#L171-L173"
            with self.assertRaises(ValueError):
                a.corpus()
        with self.assertRaises(ValueError):
            a.location("config.py#L5-L4")

    def test_source_removal_precedes_retrieval(self):
        study = a.prepare(self.data)
        first, second = study.gold[0]
        refs = study.refs
        extra = refs.index("README.md#L171-L173")
        for i, k in enumerate([first, extra, second]):
            self.data["cosine"][0][k] = 1 - i / 10
        study = a.prepare(self.data)
        self.assertEqual(study.hits[0], [first, extra, second])
        self.assertEqual(study.hits[4][0], second)
        self.assertEqual(len(study.gold), 96)
        self.assertEqual(
            study.gold[:8],
            [[first, second]] * 2 + [[first]] * 2 + [[second]] * 2 + [[]] * 2,
        )
        for d, (hits, valid) in enumerate(zip(study.hits, study.gold, strict=True)):
            removed = {
                a.location(refs[j])[0]
                for j in study.gold[8 * (d // 8)]
                if j not in valid
            }
            self.assertTrue(all(a.location(refs[j])[0] not in removed for j in hits))
            self.assertEqual(len(set(hits)), 3)
            for j in hits:
                self.assertIn((a.claim_id(d), j), study.pairs)
        self.assertEqual(study.questions, r.model_questions(self.data))
        for (i, j), prompt in zip(study.pairs, study.questions, strict=True):
            self.assertIn(study.docs[j], prompt)
            self.assertIn(study.claims[i], prompt)
            self.assertNotIn(study.refs[j], prompt)

    def test_common_candidate_tie_and_strict_threshold(self):
        first = {1: -0.01, 2: -0.1, 3: -0.2}
        second = {2: -0.2, 3: -0.01, 4: -1}
        self.assertEqual(
            a.select(first, second), {"rank": 1, "strict": None, "shared": None}
        )
        second[2] = -0.12
        self.assertEqual(a.select(first, second)["shared"], 2)
        self.assertIsNone(a.select(first, {4: 0})["shared"])
        borderline = {2: math.log(0.5)}
        self.assertEqual(
            a.select(borderline, borderline),
            {"rank": 2, "strict": None, "shared": None},
        )
        self.assertEqual(a.select(first, first)["strict"], 1)

    def test_escalation_is_selective_and_counts_the_union(self):
        study = a.prepare(self.data)
        perfect = [g[0] if g else None for g in study.gold]
        small = perfect.copy()
        small[:2] = [None, None]
        large = perfect.copy()
        large[2] = None
        expected = a.assess(study.gold, small)
        replay = a.escalate(study, expected, a.assess(study.gold, large))
        self.assertEqual(replay["picks"], perfect)
        self.assertEqual(len(replay["complete"]), 12)
        self.assertEqual(len(replay["sent"]), 26)
        self.assertEqual(
            replay["pairs"],
            len(
                {
                    (a.claim_id(i), j)
                    for i in [0, 1] + [i for i in range(96) if i % 8 >= 6]
                    for j in study.hits[i]
                }
            ),
        )
        large[6] = 0
        replay = a.escalate(study, expected, a.assess(study.gold, large))
        self.assertFalse(replay["passes"])
        self.assertEqual(replay["unsupported"], [7])
        self.assertFalse(replay["checks"]["no_more_unsupported"])

    def test_all_abstain_has_no_complete_fact(self):
        study = a.prepare(self.data)
        result = a.assess(study.gold, [None] * 96)
        self.assertFalse(result["complete"])
        self.assertEqual(len(result["withheld"]), 72)

    def test_bad_cosine_or_version(self):
        self.data["cosine"][3][1] = math.nan
        with self.assertRaises(ValueError):
            a.prepare(self.data)
        self.data["format"] = "apostate-search/1"
        with self.assertRaises(ValueError):
            a.prepare(self.data)

    def test_wrong_score_identity(self):
        with self.assertRaises(ValueError):
            a.audit(self.data, {"gpu": {"settings": {}}})


class LocalSharedTests(unittest.TestCase):
    def test_check_picks_a_lower_ranked_line_and_preserves_numbers(self):
        import evidence

        x = {0: -0.03, 1: -0.09, 2: -4}
        y = {0: -0.5, 1: -0.06, 2: -0.05}
        rows = [x, x, x, y, y, y]
        nums = [2, 4, 6]
        strict = evidence.check_matches(rows, nums, 0.5)
        self.assertIsNone(strict["For"]["line"])
        proposal = evidence.check_matches(rows, nums, 0.5, shared=True)
        self.assertEqual(proposal["For"]["line"], 4)
        self.assertEqual(proposal["Against"]["line"], 4)
        self.assertAlmostEqual(proposal["For"]["lower_share"], math.exp(-0.09))

    def test_no_silent_fallback_or_extra_inference(self):
        import evidence

        with self.assertRaisesRegex(ValueError, "opposite"):
            evidence.find("claim", ["A"], "embed", "llm", shared=True)
        self.assertEqual(
            r.shared_pick({1: 0}, {2: 0}, 0.5), (None, "no shared passage")
        )
        with (
            patch("evidence.checkpoints.verify"),
            patch("evidence.encoder_for"),
            patch("evidence.search", return_value=[[1.0]] * 6),
            patch(
                "evidence.hf_scores", return_value=([[10, 0, 0], [0, 10, 0]], {})
            ) as call,
        ):
            report = evidence.find(
                "claim",
                ["discarded", "actual"],
                "embed",
                "model",
                opposite="negation",
                shared=True,
                omit=[1],
            )
        call.assert_called_once()
        self.assertEqual(report["check"]["results"]["For"]["line"], 2)
        self.assertEqual(report["check"]["threshold"], 0.5)
        self.assertIsNone(report["check"]["results"]["Against"]["line"])


class ArchiveResults(unittest.TestCase):
    def test_published_replay_and_machine_changes(self):
        data, runs = a.published()
        experiment = a.audit(data, runs)
        self.assertEqual(experiment["missed_shortlist"], [])
        self.assertEqual(experiment["unique_pairs"], 143)
        methods = experiment["results"]
        self.assertEqual(len(methods), 14)
        self.assertEqual(methods["gpu-shared"], methods["cpu-shared"])
        self.assertEqual(len(methods["gpu-shared"]["valid"]), 66)
        self.assertEqual(len(methods["gpu-shared"]["complete"]), 9)
        self.assertNotEqual(methods["gpu-strict"], methods["cpu-strict"])
        self.assertNotIn("escalate", a.audit(data, {"gpu": runs["gpu"]})["results"])
        follow = methods["escalate"]
        self.assertEqual(follow["unsupported"], [39, 40, 95, 96])
        self.assertEqual((len(follow["sent"]), follow["pairs"]), (34, 90))
        self.assertFalse(follow["passes"])
        self.assertEqual(
            {name for name, passes in follow["checks"].items() if not passes},
            {"no_more_unsupported", "under_half_pairs"},
        )
        study = a.prepare(data)
        absent = {
            (a.claim_id(d), j)
            for d, gold in enumerate(study.gold)
            if not gold and d + 1 in follow["sent"]
            for j in study.hits[d]
        }
        self.assertEqual(len(absent), 72)
        self.assertNotIn(
            "escalate",
            a.audit(data, {"cpu": runs["cpu"], "mac": runs["mac"]})["results"],
        )

    def test_reader(self):
        import build

        page = build.archive_reader()
        self.assertEqual(page, (a.HERE / "index.html").read_text(encoding="utf-8"))
        self.assertNotIn("##DATA##", page)
        self.assertNotIn("<script src=", page)
