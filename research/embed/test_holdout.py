# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest

from concordance import Concordance, cutoff, language_for, result
from embed import Embed
from holdout import compare, verify
from records import records
from transfer import transfer
from verify import load


class Holdout(unittest.TestCase):
    def test_collection(self):
        titles = {r["title"] for s in ("train", "dev", "test") for r in records(s)}
        rows = transfer()
        self.assertEqual(len(rows), 96)
        self.assertEqual(len({r["title"] for r in rows}), 24)
        self.assertTrue(titles.isdisjoint(r["title"] for r in rows))
        for i in range(0, len(rows), 4):
            self.assertEqual(len({r["value"] for r in rows[i : i + 4]}), 4)
        for lang in ("en", "zh"):
            self.assertEqual({language_for(r[lang]) for r in rows}, {lang})

    def test_routing(self):
        self.assertIs(Embed, Concordance)
        self.assertEqual(language_for("92"), "global")
        self.assertEqual(language_for("東京 TV"), "en")
        train, _ = load()
        self.assertEqual(cutoff(train), cutoff(train, "global"))
        self.assertNotEqual(cutoff(train, "zh"), cutoff(train, "en"))
        with self.assertRaises(ValueError):
            cutoff(train, "missing")

    def test_review_declined(self):
        titles = ["Box", "Shelf", "Room"]
        scores = [0.6, 0.8, 0.8]
        self.assertNotIn("candidate", result(titles, scores, 0.9))
        rejected = result(titles, scores, 0.9, show_best=True)
        self.assertIsNone(rejected["result"])
        self.assertEqual(rejected["candidate"], "Shelf")
        accepted = result(titles, scores, 0.8, show_best=True)
        self.assertEqual(accepted["candidate"], accepted["result"])

    def test_decision(self):
        d = verify()
        self.assertTrue(d["summary"]["switch"])
        for method, before, after in (
            ("full", 60, 76),
            ("prefix", 33, 39),
            ("embed", 86, 110),
        ):
            scores = d["summary"][method].values()
            self.assertEqual(sum(r["global"] for r in scores), before)
            self.assertEqual(sum(r["separate"] for r in scores), after)
            for row in scores:
                self.assertEqual(
                    row["separate"] - row["global"],
                    len(row["gained"]) - len(row["lost"]),
                )
                self.assertTrue(set(row["gained"]).isdisjoint(row["lost"]))
        self.assertEqual(
            [d["summary"]["embed"][k]["separate"] for k in ("en", "zh")], [80, 30]
        )
        d["runs"]["embed"]["other"][0] = 0
        with self.assertRaises(ValueError):
            compare(load()[0], d)


if __name__ == "__main__":
    unittest.main()
