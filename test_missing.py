# SPDX-License-Identifier: AGPL-3.0-or-later
import math
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import evidence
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


class NoteTests(unittest.TestCase):
    def test_withheld_pick_does_not_hide_ranking(self):
        rows = [[0.7, 0.3], [0.2, 0.9], [0.9, 0.1]] * 2
        scores = [[2, 0, 0], [0, 2, 0], [2, 0, 0], [0, 2, 0]]
        with (
            patch("checkpoints.verify"),
            patch("evidence.encoder_for"),
            patch("evidence.search", return_value=rows) as search,
            patch("evidence.hf_scores", return_value=(scores, {})) as model,
        ):
            d = evidence.find(
                "claim",
                ["One", "", "Omitted", "Two"],
                "embed",
                "4b",
                opposite="negation",
                check=0.5,
                omit=[3],
            )
        self.assertEqual(search.call_args.args[2], ["One", "Two"])
        self.assertNotIn("Omitted", str(model.call_args))
        self.assertEqual([p["line"] for p in d["passages"]], [1, 4])
        self.assertEqual(d["omitted"], [3])
        self.assertIsNone(d["check"]["results"]["For"]["line"])
        self.assertEqual(d["check"]["results"]["For"]["reason"], "wordings disagree")
        self.assertEqual(d["rankings"]["Qwen3 4B"]["For"]["claim"]["lines"], [1, 4])
        with redirect_stdout(StringIO()) as out:
            evidence.display(d)
        self.assertIn("No clear match", out.getvalue())
        self.assertIn("[4] Two", out.getvalue())
        self.assertNotIn("Omitted", out.getvalue())

    def test_require_meaningful_cutoff_and_lines(self):
        for opts in (
            {"check": 0.5},
            {"model": "4b", "check": -0.01},
            {"model": "4b", "check": math.nan},
            {"omit": [0]},
            {"omit": [1]},
            {"omit": [2]},
            {"omit": [3]},
        ):
            with self.assertRaises(ValueError):
                evidence.find("claim", ["Text", ""], None, **opts)

    def test_checks_a_single_wording_or_both(self):
        rows = [{0: -0.01, 1: -5}, {0: -10, 1: -1}, {0: -3, 1: -0.01}]
        answer = evidence.check_matches(rows, [2, 4], 0.5)
        self.assertEqual(answer["For"]["line"], 2)
        self.assertIsNone(answer["Against"]["line"])
        self.assertNotIn("Inconclusive", answer)
        answer = evidence.check_matches(rows + rows[::-1], [2, 4], 0)
        self.assertIsNone(answer["For"]["line"])
        self.assertEqual(answer["Against"]["line"], 4)

    def test_pinned_model_sizes(self):
        with (
            patch("checkpoints.verify") as verify,
            patch("evidence.encoder_for"),
            patch("pathlib.Path.is_file", return_value=True),
            patch(
                "checkpoints.digest",
                return_value=r.checkpoints.PINS["q14"]["files"]["config.json"],
            ),
            patch("evidence.search", return_value=[[1.0]] * 3),
            patch("evidence.hf_scores", return_value=([[1, 2, 3]], {})),
        ):
            report = evidence.find("claim", ["saved"], "embed", "model", check=0.5)
        self.assertEqual(verify.call_args_list[0].args[1], r.checkpoints.PINS["q14"])
        self.assertIn("Qwen3 14B", report["rankings"])


class PublishedTests(unittest.TestCase):
    def test_same_prompts_on_every_machine(self):
        data, runs = m.published()
        study = m.prepare(data)
        self.assertEqual(len(study.pairs), 177)
        self.assertEqual(len({run["prompts"] for run in runs.values()}), 1)
        self.assertEqual(study.questions, r.model_questions(data))
        for i, j in enumerate(study.gold):
            self.assertEqual(study.gold[i ^ 3], j)
            self.assertNotIn(j, study.hits["removed"][i])
            earlier = study.hits["present"][i]
            if j not in earlier:
                self.assertEqual(earlier, study.hits["removed"][i])
            topic = study.topics[i // 4]
            for doc in study.hits["off_topic"][i]:
                self.assertNotIn(study.docs[doc], [x[0] for x in topic["accounts"]])

    def test_reject_swapped_device_or_modified_report(self):
        data, runs = m.published()
        for name in ("gpu", "mac", "large"):
            with self.assertRaisesRegex(ValueError, "settings"):
                m.audit(data, {name: runs["cpu"]})
        for key in ("prompts", "revision", "tokens", "shortlist", "checkpoint"):
            with self.assertRaisesRegex(ValueError, "inputs"):
                m.audit(data, {"cpu": {**runs["cpu"], key: "wrong"}})
        with self.assertRaisesRegex(ValueError, "finite"):
            m.audit(
                data, {"gpu": {**runs["gpu"], "scores": runs["gpu"]["scores"][:-1]}}
            )

    def test_cost_of_abstaining(self):
        summary = m.audit(*m.published())
        self.assertEqual(summary["requests"], 48)
        self.assertEqual(summary["eligible"], [])
        self.assertEqual(
            summary["missed_shortlist"], [5, 8, 21, 25, 26, 27, 30, 31, 38, 39, 46, 47]
        )
        for name, numbers in {
            "cpu": (25, 12, 2, 12, 5),
            "gpu": (24, 12, 2, 12, 5),
            "large": (29, 16, 10, 8, 8),
            "mac": (28, 16, 6, 14, 6),
        }.items():
            reports = summary["results"][name]
            both = reports["both"]
            self.assertEqual(
                (
                    len(reports["rank"]["correct"]),
                    len(both["correct"]),
                    len(both["false_removed"]),
                    len(both["switches"]),
                    len(both["lost_against"]),
                ),
                numbers,
            )
            self.assertEqual(both["false_off_topic"], [])
            for stats in reports.values():
                self.assertEqual(
                    sorted(stats["correct"] + stats["wrong"] + stats["withheld"]),
                    list(range(1, 49)),
                )
                self.assertTrue(set(stats["switches"]).issubset(stats["correct"]))
                self.assertTrue(
                    set(stats["switches"]).isdisjoint(stats["false_removed"])
                )

    def test_reader(self):
        import build

        self.assertEqual(
            (m.HERE / "index.html").read_text(encoding="utf-8"), build.missing_reader()
        )

    def test_reader_ignores_last_bit_of_computed_shares(self):
        import build

        old = r.logprob
        expected = build.missing_reader()
        for direction in (math.inf, -math.inf):

            def other_platform(scores, direction=direction):
                return [math.nextafter(x, direction) for x in old(scores)]

            with patch.object(r, "logprob", other_platform):
                self.assertEqual(build.missing_reader(), expected)
