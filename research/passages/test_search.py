# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run with python -S -m unittest test_search. No downloads or ML runtime."""

import json
import math
import tempfile
import unittest
from pathlib import Path

from corpus import read, unpack
from search import BM25, fuse, lookup, order, paragraphs
from verify import check_rank, paired


class SearchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_locations(self):
        (self.folder / "b.txt").write_bytes(b"\ncoffee\n\n")
        inner = self.folder / "a"
        inner.mkdir()
        (inner / "note.md").write_text(
            "\ufeff  office  hours \n Monday\n  \n\ntea\n", encoding="utf-8"
        )
        (self.folder / "x.bin").write_bytes(b"\x00")
        self.assertEqual(
            list(paragraphs(self.folder)),
            [
                (f"{Path('a') / 'note.md'}:1-2", "office hours Monday"),
                (f"{Path('a') / 'note.md'}:5-5", "tea"),
                ("b.txt:2-2", "coffee"),
            ],
        )

    def test_skip_links(self):
        src = self.folder / "file.txt"
        src.write_text("test")
        try:
            (self.folder / "link.txt").symlink_to(src)
        except OSError:
            self.skipTest("symlinks unavailable")
        self.assertEqual(list(paragraphs(self.folder)), [("file.txt:1-1", "test")])

    def test_frequency_and_length(self):
        ix = BM25(["Cat cat", "mouse running", "cat"])
        scores = ix.score("cat")
        idf = math.log(4 / 2.5)
        self.assertAlmostEqual(
            scores[0], idf * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 2 / (5 / 3)))
        )
        self.assertEqual(scores[1], 0)
        self.assertAlmostEqual(
            scores[2], idf * 2.2 / (1 + 1.2 * (0.25 + 0.75 / (5 / 3)))
        )
        self.assertEqual(scores, ix.score("CAT Cat_cat"))
        self.assertEqual(lookup(["Straße", "other"])("STRASSE"), [0])

    def test_empty_and_ties(self):
        find = lookup(["...", "blue", "other", "blue"])
        self.assertEqual(find("blue"), [1, 3])
        self.assertEqual(find("absent"), [])
        self.assertEqual(find("blue", 1), [1])
        for a, b in [(" ", 1), ("word", 0)]:
            with self.assertRaises(ValueError):
                find(a, b)
        with self.assertRaises(ValueError):
            lookup([])
        with self.assertRaises(ValueError):
            lookup(["x"], method="fusion")
        self.assertEqual(order([1, 1, 1]), [0, 1, 2])

    def test_fusion(self):
        self.assertEqual(fuse([0, 0, 0], [0, 1, 2], [2, 1, 0]), [2, 1, 0])
        self.assertEqual(fuse([2, 1, 0], [0, 1, 2], [1, 0, 2]), [0, 1, 2])
        self.assertEqual(fuse([0, 1, 0], [1, 0, 2], [0, 2, 1]), [1, 0, 2])

    def test_exact_support(self):
        def answer(s, flag=False):
            return {"answer": {"unanswerable": flag, "evidence": [s]}}

        sample = {
            "p": {
                "title": "Paper",
                "abstract": "A",
                "full_text": [{"paragraphs": ["a b", "  ", "c", "a  b"]}],
                "qas": [
                    {
                        "question_id": "1",
                        "question": "q",
                        "answers": [answer(" a\nb "), answer("c", True)],
                    },
                    {"question_id": "2", "question": "q", "answers": [answer("a")]},
                    {
                        "question_id": "3",
                        "question": "q",
                        "answers": [answer("a b", True)],
                    },
                    {"question_id": "4", "question": "q", "answers": [answer("")]},
                ],
            }
        }
        texts, labels = unpack(sample)
        self.assertEqual(texts["bodies"], ["a b", "c", "a b"])
        self.assertEqual(texts["whole"], ["Paper\nA\na b\nc\na b"])
        self.assertEqual(labels["rows"][0], ["1", 0, [0, 2], None])
        self.assertEqual(
            [r[3] for r in labels["rows"]], [None, "unmatched", "unanswered", "uncited"]
        )
        path = self.folder / "file.json"
        path.write_text(json.dumps(sample))
        with self.assertRaises(ValueError):
            read(path)

    def test_rank_audit(self):
        check_rank([2, 5, 4, 3], 3, 6, [3, 4], 5)
        for row in (
            [1, 5, 4, 3],
            [2, 5, 4, 4],
            [2, 0, 4, 3],
            [3, 5, 3, 4],
            [None, 5, 3, 4],
        ):
            with self.assertRaises(ValueError):
                check_rank(row, 3, 6, [3, 4], 5)
        self.assertEqual(
            paired([[1], [4], [None]], [[4], [1], [None]], 1),
            {"gained": [1], "lost": [0]},
        )
