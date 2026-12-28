# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest

import either as e
import wording as w


class Wording(unittest.TestCase):
    def setUp(self):
        self.base = e.read(e.HERE / "gpu.json")
        self.test = {
            **w.identity("gpu"),
            "settings": self.base["settings"],
            "replies": self.base["replies"][:216] * 3,
        }

    def test_only_sentence_changes(self):
        qs = w.questions()
        self.assertEqual(len(set(qs)), 648)
        self.assertEqual(
            e.fingerprint(qs),
            "747dda714a3ad9dee26b66d9ebda90e234442254e313f9f3a68b2b623b7b43dd",
        )
        for i in range(216):
            self.assertEqual(qs[i].replace(w.CUE, ""), qs[i + 216])
            self.assertEqual(qs[i].replace(w.CUE, w.CONTROL), qs[i + 432])
        self.assertEqual(w.first("\n TRUE. \n FALSE"), "TRUE")
        self.assertEqual(w.first(""), "INVALID")

    def test_stop_on_failed_replay(self):
        stats = w.audit(self.test, "gpu", self.base)
        self.assertEqual(stats["direct"]["first"], {"UNKNOWN": 216})
        self.assertEqual(stats["short"]["right_lost"], [])
        self.test["replies"][216] = "TRUE\n extra"
        stats = w.audit(self.test, "gpu", self.base)
        self.assertEqual(stats["short"]["first_correct_gained"], [1])
        self.assertEqual(stats["short"]["right_gained"], [])
        self.test["replies"][0] += "."
        with self.assertRaises(ValueError):
            w.audit(self.test, "gpu", self.base)
