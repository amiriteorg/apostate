# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import tempfile
import unittest
from pathlib import Path

import review_pack as p
from protocol import correction_rows, reverse_entries


def review(pack):
    decisions = {
        p.fingerprint([facts, claim]): key
        for _, facts, claim, key, _ in correction_rows(pack)
    }
    return {
        "format": "apostate-review/1",
        "ratings": [
            {"id": t["id"], "label": decisions[t["id"]], "why": "Test reason."}
            for t in p.sheet(pack)
        ],
    }


class PackTests(unittest.TestCase):
    def setUp(self):
        self.items = p.read(p.HERE / "practice.json")

    def test_blind_html_excludes_key_and_escapes_text(self):
        self.items[0].update(
            name="private name",
            rule="A </script> tag is mentioned.",
            why=["private reason", "other private reason"],
        )
        html = p.page(self.items)
        self.assertNotIn("private", html)
        self.assertNotIn("A </script>", html)
        self.assertEqual(html.count("</script>"), 1)
        for task in p.sheet(self.items):
            self.assertEqual(set(task), {"facts", "claim", "id"})
        self.assertEqual(len(p.sheet(self.items)), 24)

    def test_agreement_is_bound_to_records(self):
        ratings = review(self.items)
        p.check(self.items, ratings)
        self.items[0]["change"] += " Extra detail."
        with self.assertRaisesRegex(ValueError, "different records"):
            p.check(self.items, ratings)

    def test_disagreement_and_incomplete_answers(self):
        ratings = review(self.items)
        ratings["ratings"][0]["label"] = "UNKNOWN"
        with self.assertRaisesRegex(ValueError, "disagreements"):
            p.check(self.items, ratings)
        ratings["ratings"][0]["why"] = "  "
        with self.assertRaisesRegex(ValueError, "incomplete"):
            p.check(self.items, ratings)
        ratings["ratings"].pop()
        with self.assertRaises(ValueError):
            p.check(self.items, ratings)

    def test_seal_requires_new_questions_and_all_three_topics(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "test"
            with self.assertRaisesRegex(ValueError, "ten problems"):
                p.seal(self.items, review(self.items), out)
            mock = [
                {
                    **self.items[0],
                    "name": str(k),
                    "topic": p.TOPICS[k % 3],
                    "rule": f"Simulation {k}.",
                }
                for k in range(30)
            ]
            copied = [self.items[0]] + mock[1:]
            with self.assertRaisesRegex(ValueError, "public practice"):
                p.seal(copied, review(copied), out)
            # A public second starting record stays public under a new name.
            reverse = reverse_entries(self.items)
            leaked = [dict(reverse[0], name="Renamed")] + mock[1:]
            with self.assertRaisesRegex(ValueError, "public practice"):
                p.seal(leaked, review(leaked), out)
            self.assertFalse(out.exists())
            rating = review(mock)
            receipt = p.seal(mock, rating, out)
            self.assertEqual(receipt["prompts"], 180)
            self.assertEqual(
                receipt["pack_sha256"],
                p.fingerprint(json.loads((out / "problems.json").read_text())),
            )
            with self.assertRaises(FileExistsError):
                p.seal(mock, rating, out)

    def test_receipt_binds_questions_review_and_scoring(self):
        import corrections as c

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "test"
            pack = out / "problems.json"
            mock = [
                {
                    **self.items[0],
                    "name": str(i),
                    "rule": f"Simulation {i}.",
                    "topic": p.TOPICS[i % 3],
                }
                for i in range(30)
            ]
            ratings = review(mock)
            receipt = p.seal(mock, ratings, out)
            self.assertEqual(p.verify(pack, receipt), mock)
            self.assertEqual(len(c.inputs(pack, receipt)[2]), 180)
            data = c.read(c.HERE / "cpu.json")
            data.update(c.identity(pack, receipt))
            for run in data["arms"].values():
                run["logp"] = [[-1, -2, -3]] * 180
                run["replies"] = ["TRUE"] * 180
            self.assertEqual(data["review_receipt"], p.fingerprint(receipt))
            self.assertFalse(c.audit(data, pack, receipt)["clears_screen"])
            with self.assertRaisesRegex(ValueError, "receipt"):
                c.audit(data, pack)
            with self.assertRaisesRegex(ValueError, "receipt"):
                p.verify(pack, {**receipt, "records": 59})
            (out / "review.json").write_text(json.dumps(ratings, sort_keys=True))
            self.assertEqual(p.verify(pack, receipt), mock)
            ratings["ratings"][0]["why"] = "Changed after review."
            (out / "review.json").write_text(json.dumps(ratings))
            with self.assertRaisesRegex(ValueError, "receipt"):
                c.audit(data, pack, receipt)
            revised = p.receipt_for(mock, ratings)
            (out / "receipt.json").write_text(json.dumps(revised))
            with self.assertRaisesRegex(ValueError, "receipt"):
                p.verify(pack, receipt)
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                c.audit(data, pack, revised)
            mock[0]["claim"] = "Different question"
            pack.write_text(json.dumps(mock))
            with self.assertRaisesRegex(ValueError, "receipt"):
                c.inputs(pack, revised)
