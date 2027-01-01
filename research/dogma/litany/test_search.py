# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test local ranking, including losing matches and ambiguous margins."""

import contextlib
import io
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import litany as l
import lookup
import search
import vectors

import archive
import retrieval


class Retrieval(unittest.TestCase):
    def test_reverse(self):
        for k in archive.collection():
            z = archive.opposite(k)
            self.assertNotEqual(k, z)
            self.assertEqual(archive.opposite(z), k)
            self.assertEqual(z[:-1], k[:-1])
        self.assertEqual(len(retrieval.texts()), 224)
        self.assertEqual(len(archive.collection()), 64)

    def test_shortlist(self):
        docs = {"a": [1, 0], "b": [0.95, -0.31], "c": [0.6, -0.8]}
        ordered, raw, diff = archive.rank([1, 0], [0, 1], docs, 2)
        self.assertEqual(ordered["ordinary"], ["a", "b", "c"])
        self.assertEqual(ordered["global"][0], "c")
        self.assertEqual(ordered["shortlist"], ["b", "a"])
        self.assertEqual(raw["a"], diff["a"])
        self.assertGreater(diff["c"], diff["b"])
        self.assertGreater(diff["b"], diff["a"])
        for n in (1, 4):
            with self.assertRaises(ValueError):
                archive.rank([1, 0], [0, 1], docs, n)

    def test_ties(self):
        for x in (0, -1e-6, 1e-6):
            self.assertEqual(retrieval.outcome(x), "tie")
        t, _, _ = archive.rank([1, 0], [0, 1], {"b": [1, 2], "a": [1, 2]}, 2)
        for k in archive.RULES:
            self.assertEqual(t[k], ["a", "b"])

    def test_wrong_dimension(self):
        with self.assertRaises(ValueError):
            retrieval.cosine([1, 2], [3])
        self.assertAlmostEqual(retrieval.cosine([1, 1], [0, 7]), math.sqrt(0.5))

    def test_invalid_archive_vectors(self):
        data = l.lines("transfer-vectors.jsonl")
        with self.assertRaises(ValueError):
            archive.evaluate(data[:-1])
        for bad in (dict(data[0], text="Wrong"), dict(data[0], vector=[]), data[1]):
            with self.assertRaises(ValueError):
                archive.evaluate([bad, *data[1:]])

    def test_data_and_negative_results(self):
        got = lookup.verify()
        ball = search.verify()
        self.assertEqual(got["encoders"]["qwen"]["global"]["wrong_project"], 27)
        self.assertEqual(got["encoders"]["qwen"]["shortlist"]["losses"], 2)
        self.assertFalse(ball["predictions"]["retention"])
        self.assertEqual(ball["encoders"]["qwen"]["all"]["paired"], 384)
        self.assertEqual(ball["encoders"]["concordance"]["all"]["losses"], 9)

    def test_independent_ranking(self):
        lookup.audit()
        search.audit()


class LocalSearch(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.txt = Path(folder.name) / "records.txt"
        self.txt.write_text("A\n\nB\nC\n", encoding="utf-8")

    def run_search(self, **changes):
        args = SimpleNamespace(
            records=self.txt,
            query="Sync off",
            opposite="Sync on",
            model=None,
            limit=2,
            demo=None,
            encoder=None,
            index=None,
        )
        vars(args).update(changes)
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            lookup.lookup(args)
        return stream.getvalue()

    @patch.object(vectors, "api")
    def test_no_call(self, api):
        for changes in (
            {"query": None},
            {"query": "Sync on"},
            {"limit": 1},
            {"limit": 4},
            {"opposite": " "},
            {"encoder": "q8"},
            {"demo": 1},
        ):
            with self.assertRaises(ValueError):
                self.run_search(**changes)
        api.assert_not_called()

    @patch.object(
        vectors,
        "api",
        return_value={"models": [{"name": vectors.NAME, "remote_host": "remote"}]},
    )
    def test_cloud_model(self, api):
        with self.assertRaises(ValueError):
            self.run_search()
        api.assert_called_once_with("tags")

    @patch.object(vectors, "api")
    def test_index(self, api):
        path = self.txt.with_suffix(".json")
        tags = {"models": [{"name": vectors.NAME, "digest": "first"}]}
        query = {"embeddings": [[1, 0], [0, 1]]}
        docs = {"embeddings": [[1, 0], [0.95, -0.31], [0.6, -0.8]]}
        api.side_effect = [tags, query, docs, tags, query]
        first = self.run_search(index=path)
        self.assertIn('shortlist first "B" line 3', first)
        self.assertEqual(self.run_search(index=path, query="New query"), first)
        self.assertEqual(api.call_count, 5)
        original = path.read_bytes()
        self.assertNotIn(b"Sync off", original)
        api.side_effect = [
            {"models": [{"name": vectors.NAME, "digest": "second"}]},
            tags,
            tags,
        ]
        with self.assertRaisesRegex(ValueError, "Different records"):
            self.run_search(index=path)
        self.txt.write_text("A\nC\nB\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Different records"):
            self.run_search(index=path)
        self.assertEqual(path.read_bytes(), original)
        self.txt.write_text("A\nB\nC\n", encoding="utf-8")
        path.write_bytes(original.replace(b"0.95", b"0.96"))
        with self.assertRaisesRegex(ValueError, "Damaged index"):
            self.run_search(index=path)

    @patch.object(vectors, "api")
    def test_strict_embedding(self, api):
        for data in ([[0, 0], [1, 1]], [[math.nan, 0], [1, 0]], [[1, 0]]):
            api.side_effect = [
                {"models": [{"name": vectors.NAME}]},
                {"embeddings": data},
            ]
            with self.assertRaises(ValueError):
                self.run_search()

    @patch.object(vectors, "api")
    def test_live(self, api):
        api.side_effect = [
            {"models": [{"name": vectors.NAME}]},
            {"embeddings": [[1, 0], [0, 1]]},
            {"embeddings": [[1, 0], [0.95, -0.31], [0.6, -0.8]]},
        ]
        text = self.run_search()
        self.assertIn('ordinary first "A"', text)
        self.assertIn('shortlist first "B"', text)
        self.assertEqual(
            api.call_args_list[1].args[1]["input"],
            [vectors.PREFIX + t for t in ("Sync off", "Sync on")],
        )
        self.assertEqual(api.call_args_list[2].args[1]["input"], ["A", "B", "C"])
        for call in api.call_args_list[1:]:
            self.assertIs(call.args[1]["truncate"], False)


if __name__ == "__main__":
    unittest.main()
