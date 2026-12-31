# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check that the word test and the saved input evidence survive packaging."""

import unittest

import bundle
import precedence as p
import score
import test_precedence
import word


def extra(group):
    return [
        dict(row, id=q["id"]) for row, q in zip(group[:32], word.ITEMS, strict=True)
    ]


class TestBundle(unittest.TestCase):
    def test_padding(self):
        data = p.read(bundle.DATA / "inputs.json")
        bundle.verify_inputs(data)
        key = next(iter(data["ids"]))
        data["ids"][key][0] += 1
        self.assertRaises(ValueError, bundle.verify_inputs, data)

    def test_insertion(self):
        self.assertEqual(word.inserted([1, 2], [1, 3, 2]), 3)
        self.assertIsNone(word.inserted([1, 2], [4, 3, 2]))
        self.assertIsNone(word.inserted([1], [1, 2, 3]))
        self.assertIsNone(word.inserted([1, 2], [1, 2]))
        for old, q in zip(p.ITEMS[:32], word.ITEMS, strict=True):
            self.assertEqual(
                old["prompt"].replace("a local model", "a local AI model"), q["prompt"]
            )

    def test_effect(self):
        initial = score.score(test_precedence.sample(counts=(6, 7, 8)))[0]
        for n, met in ((4, True), (5, False)):
            rows = extra(test_precedence.sample(counts=(1, 2, n))["final"])
            summary, records = word.compare(rows, initial)
            self.assertEqual(len(records), 32)
            self.assertEqual(summary["opening"]["met"], met)
            self.assertEqual(summary["opening"]["position"]["net"], n - 8)
            self.assertEqual(len(summary["opening"]["new_user"]), 8 - n)
        self.assertRaises(ValueError, word.compare, rows[:-1], initial)
        rows = extra(test_precedence.sample(counts=(1, 2, 4))["final"])
        for r in rows[-6:]:
            r["text"] = p.ROLES["board"]
        self.assertFalse(word.compare(rows, initial)[0]["opening"]["met"])

    def test_page(self):
        groups = test_precedence.sample()
        groups["sft"][0]["text"] = "</script><img src=x>"
        content = bundle.page(groups, extra(groups["final"]))
        self.assertNotIn(b"@@", content)
        self.assertNotIn(b"</script><img", content)
        self.assertIn(b"\\u003c/script>", content)
        self.assertEqual(
            bundle.archive({"a": b"a", "b": b"b"}),
            bundle.archive({"b": b"b", "a": b"a"}),
        )


if __name__ == "__main__":
    unittest.main()
