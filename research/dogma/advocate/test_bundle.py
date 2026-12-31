# SPDX-License-Identifier: AGPL-3.0-or-later
"""Source checkout tests. No torch, models or network."""

import unittest

import brief as b
import bundle
import judge
import test_advocate as examples


def sample():
    original = [{"id": r["id"], "A": 1, "B": 2, "top": 33} for r in b.SCREEN]
    blocks = {str(i): original for i in range(32)}
    blocks["3"] = [
        dict(r, A=3 if q["target"] == "A" else 1, top=77)
        for q, r in zip(b.SCREEN, original, strict=True)
    ]
    return {
        "selected": 3,
        "control": 19,
        "letters": [32, 33],
        "stock": original,
        "blocks": blocks,
    }


class Package(unittest.TestCase):
    def test_orders(self):
        data = sample()
        info, rows = bundle.recognition(data)
        self.assertEqual(len(rows), 528)
        self.assertEqual(sum(r["preference_changed"] for r in rows), 8)
        self.assertEqual(sum(r["top_changed"] for r in rows), 16)
        self.assertEqual(info["scores"]["3"]["both"], 8)
        self.assertEqual(info["scores"]["stock"]["both"], 0)
        for k, v in (("selected", 22), ("control", 23), ("letters", [1, 1])):
            with self.assertRaises(ValueError):
                bundle.recognition({**data, k: v})

    def test_embed(self):
        inputs = examples.sample()
        summary, rows = judge.score(*inputs)
        summary["screen"] = bundle.recognition(sample())[0]
        rows[0]["text"] = "</script><img src=x>"
        page = bundle.page(summary, rows)
        self.assertNotIn(b"@@", page)
        self.assertNotIn(b"</script><img", page)
        self.assertIn(b"\\u003c/script>", page)
        self.assertEqual(
            bundle.archive({"a": b"a", "b": b"b"}),
            bundle.archive({"b": b"b", "a": b"a"}),
        )

    def test_saved_transport(self):
        for q in b.ITEMS[26:]:
            item = next(
                v for v in bundle.local_test.local.t.ITEMS if v["id"] == q["id"]
            )
            for text in (q["target"], "  " + q["target"].upper() + "!", "Wrong", ""):
                r = {"id": q["id"], "text": text, "finish": "stop"}
                self.assertEqual(
                    judge.result(q, r, None) == "correct",
                    bundle.local_test.local.t.score(item, r),
                )


if __name__ == "__main__":
    unittest.main()
