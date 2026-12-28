# SPDX-License-Identifier: AGPL-3.0-or-later
import importlib.util
import math
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import build
import evidence
import rerank as r
from protocol import LABELS


class EvidenceTests(unittest.TestCase):
    def test_split_and_reversal(self):
        train, test = r.topics()
        claims, docs = r.corpus(test)
        self.assertEqual(
            (len(train), len(test), len(claims), len(docs)), (16, 12, 24, 48)
        )
        gold = list(r.targets(test, docs))
        self.assertEqual(len(set(gold)), 36)
        for i, topic in enumerate(test):
            t, f, u, nt, nf, nu = gold[6 * i : 6 * i + 6]
            self.assertEqual([nt, nf, nu], [f, t, u])
            self.assertEqual(
                {docs[t], docs[f], docs[u]}, {row[0] for row in topic["passages"]}
            )
            self.assertNotIn(docs.index(topic["decoy"]), gold)

    def test_model_sees_one_unlabelled_pair(self):
        questions = r.questions(["Claim one.", "Claim two."], ["A.", "B."], [(1, 0)])
        self.assertEqual(len(questions), 1)
        self.assertTrue(
            questions[0].startswith("Facts: A.\nClaim: Claim two.\nUsing only")
        )
        self.assertEqual(
            r.words("Blue, BLUE.", ["blue", "blue red", "green"]), [1, 0.5, 0]
        )
        self.assertEqual(
            r.queries(["TA"])[0],
            "Instruct: Find the passage that proves the claim.\nQuery:TA",
        )
        self.assertEqual(
            r.joint("TA", "X"),
            "Instruct: Decide whether the passage proves, disproves or leaves the claim undecided.\nQuery:Claim: TA\nPassage: X",
        )

    def test_tied_cutoff_is_by_text_and_missing_cannot_win(self):
        docs = ["z", "c", "a", "b"]
        hits, pairs = r.shortlist(["x"], docs, [[0] * 4] * 3)
        self.assertEqual(hits, [[2, 3, 1]] * 3)
        self.assertEqual(pairs, [(0, 1), (0, 2), (0, 3)])
        rows = r.reorder(hits, pairs, [[1, 0, 0], [1, 1, 0], [0, 0, 1]])
        self.assertEqual(list(map(r.winners, rows)), [[1, 2], [2], [3]])
        self.assertNotIn(0, rows[0])
        rankings = dict.fromkeys(["words", "embed", "learned"], rows * 2)
        self.assertEqual(r.compare([1, 2, 0] * 2, rankings)["embed"]["first"], 2)
        with self.assertRaises(ValueError):
            r.reorder(hits, pairs, [[1, 2, 3]] * 2)

    def test_relation_specific_shortlist_and_normalisation(self):
        m = [[0.1, 0.2, 0.3, 0.4], [0.4, 0.1, 0.2, 0.3], [0.4, 0.3, 0.1, 0.2]]
        hits, pairs = r.shortlist(["x"], list("abcd"), m)
        self.assertEqual(len(pairs), 4)
        scores = [
            r.logprob([x + 1000 for x in l])
            for l in [[30, 30, 30], [2, 1, 0], [0, 3, 1], [0, 0, 4]]
        ]
        for row in scores:
            self.assertAlmostEqual(sum(math.exp(v) for v in row), 1)
        self.assertEqual(
            list(map(r.winners, r.reorder(hits, pairs, scores))), [[1], [2], [3]]
        )

    def test_reject_incomplete_or_corrupt_scores(self):
        for matrix in (
            [[1, 2]],
            [[]],
            [[True]],
            [[None]],
            [[math.nan]],
            [[math.inf]],
            [],
            {},
        ):
            with self.assertRaises(ValueError):
                r.check_matrix(matrix, 1, 1)

    def test_counterexample_gate(self):
        def predictions(ids):
            return [{0: float(i in ids), 1: float(i not in ids)} for i in range(12)]

        for old in ("words", "embed"):
            rankings = {
                "words": predictions([]),
                "embed": predictions([]),
                "learned": predictions(range(6)),
            }
            self.assertTrue(r.compare([0] * 12, rankings)["learned"]["passes"])
            rankings[old] = predictions([1, 7])
            result = r.compare([0] * 12, rankings)["learned"]
            self.assertEqual(result["lost_counterexamples"][old], [8])
            self.assertFalse(result["passes"])
            self.assertEqual(result["topics"], 1)
            self.assertEqual(result["both_proofs"], 1)
        rankings["learned"] = predictions([0, 1, 3, 4, 7])
        self.assertFalse(r.compare([0] * 12, rankings)["learned"]["passes"])

    @unittest.skipUnless(
        importlib.util.find_spec("torch"), "Requires the local inference environment"
    )
    def test_fit_contrasts_siblings_and_exchanges_labels(self):
        import torch

        x = torch.eye(3)[[0, 1, 2, 1, 0, 2]]
        topic = {
            "claim": "C",
            "opposite": "D",
            "passages": [[str(i), key, "why"] for i, key in enumerate(LABELS)],
        }

        def encode(texts):
            self.assertEqual(
                texts, [r.joint(c, str(i)) for c in "CD" for i in range(3)]
            )
            return x

        w = r.fit(encode, [topic])
        self.assertEqual(w.dtype, torch.float32)
        self.assertEqual((x @ w).argmax(dim=1).tolist(), [0, 1, 2, 1, 0, 2])
        self.assertTrue(torch.allclose(w, (torch.eye(3) - 1 / 3) * 6 / 6.1))


class LocalSearchTests(unittest.TestCase):
    def test_bad_text_rejected_before_model_load(self):
        for claim, lines, opposite in [
            (" ", ["x"], None),
            ("ok", [" "], None),
            ("ok", ["x"], " ok "),
            ("ok", ["x"], "  "),
            ("ok", ["x" * 1201], None),
        ]:
            with self.assertRaises(ValueError):
                evidence.find(claim, lines, None, opposite=opposite)

    def test_original_line_numbers_and_optional_opposite(self):
        cosine = [
            [0.9, 0.8, 0.2, 0.1],
            [0.3, 0.7, 0.5, 0.1],
            [0.9, 0.9, 0.4, 0.1],
            [0.8, 0.2, 0.3, 0.1],
            [0.7, 0.3, 0.2, 0.5],
            [0.9, 0.9, 0.3, 0.1],
        ]
        with (
            patch("checkpoints.verify"),
            patch("evidence.encoder_for"),
            patch("evidence.search", return_value=cosine) as search,
            patch("evidence.hf_scores", return_value=([[1, 2, 3]] * 7, {})) as hf,
        ):
            report = evidence.find(
                "A",
                ["one", "", "two", "three", "\x1bfour"],
                "embed",
                "4b",
                opposite="B",
            )
            self.assertEqual(search.call_args.args[1], ["A", "B"])
            self.assertEqual(len(hf.call_args.args[1]), 7)
        self.assertEqual([x["line"] for x in report["passages"]], [1, 3, 4, 5])
        base = report["rankings"]["Embedding"]
        self.assertEqual(base["For"]["opposite"]["lines"], [1, 5, 3])
        self.assertEqual(base["Against"]["claim"]["lines"], [3, 4, 1])
        self.assertEqual(
            [x["first_match"] for x in base.values()], ["same", "different", "tie"]
        )
        self.assertTrue(report["rankings"]["Qwen3 4B"]["For"]["claim"]["tied_first"])
        with redirect_stdout(StringIO()) as out:
            evidence.display(report)
        self.assertNotIn("\x1b", out.getvalue())
        self.assertIn("[5]", out.getvalue())

    def test_one_passage_no_language_model(self):
        with (
            patch("checkpoints.verify"),
            patch("evidence.encoder_for"),
            patch("evidence.search", return_value=[[1.0]] * 3),
            patch("evidence.hf_scores") as hf,
        ):
            report = evidence.find("claim", ["", "a single passage"], "embed")
        hf.assert_not_called()
        self.assertEqual(
            report["rankings"]["Embedding"]["For"],
            {"claim": {"lines": [2], "tied_first": False}},
        )


class PublishedTests(unittest.TestCase):
    def test_equivalent_proofs_in_both_directions(self):
        self.assertEqual([r.counterpart(i) for i in range(6)], [4, 3, 5, 1, 0, 2])
        for i in range(72):
            self.assertEqual(r.counterpart(r.counterpart(i)), i)
        with self.assertRaisesRegex(ValueError, "same target"):
            r.equivalents([{0: 1}] * 6, list(range(6)))

    def test_scores_and_gate(self):
        summary, rows = r.audit(*r.published())
        self.assertEqual(
            (summary["requests"], summary["pairs"], summary["missing"]), (72, 73, [54])
        )
        self.assertEqual(
            [x["first"] for x in summary["results"].values()], [2, 30, 34, 53, 52, 53]
        )
        small = summary["results"]["learned"]
        self.assertFalse(small["passes"])
        self.assertEqual(
            small["lost_counterexamples"]["embed"], [17, 23, 38, 44, 50, 59, 65, 68]
        )
        self.assertEqual(small["lost_counterexamples"]["words"], [62])
        for model, differences in [("gpu", 1), ("mac", 18)]:
            self.assertEqual(
                sum(
                    r.winners(a) != r.winners(b)
                    for a, b in zip(rows["cpu"], rows[model], strict=True)
                ),
                differences,
            )
        self.assertEqual(
            summary["exploratory_pairs"]["cpu"],
            {"both_right": 23, "same_wrong": 5, "different": 8, "tie": 0},
        )

    def test_prompt_shortlist_and_device_binding(self):
        search, models = r.published()
        with self.assertRaisesRegex(ValueError, "settings"):
            r.audit(search, {"gpu": models["cpu"]})
        for key in ["revision", "tokens", "prompts", "labels", "shortlist"]:
            with self.assertRaisesRegex(ValueError, "prompts"):
                r.audit(search, {"cpu": {**models["cpu"], key: "wrong"}})
        with self.assertRaisesRegex(ValueError, "finite"):
            r.audit(search, {"mac": {**models["mac"], "scores": [[math.nan] * 3] * 73}})
        with self.assertRaisesRegex(ValueError, "topics"):
            r.audit({**search, "inputs": "other"}, {})
        search["cosine"][0][0] += 1e-5
        with self.assertRaisesRegex(ValueError, "shortlist"):
            r.audit(search, models)

    def test_offline_page(self):
        self.assertEqual(
            (r.HERE / "index.html").read_text(encoding="utf-8"), build.rerank_reader()
        )
