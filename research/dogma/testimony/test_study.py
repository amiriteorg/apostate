# SPDX-License-Identifier: AGPL-3.0-or-later
"""Additional checks for the research checkout. No checkpoint is loaded."""

import hashlib
import unittest

import banner
import bundle
import judge
import muse
import test_testimony as samples
import trial as t


class Comparisons(unittest.TestCase):
    def test_matched_questions(self):
        items = banner.items()
        originals = {v["prompt"] for v in t.ITEMS}
        self.assertEqual(len(originals & {v["prompt"] for v in items}), 4)
        self.assertEqual(len(items), 72)
        expected = next(
            v["prompt"] for v in t.ITEMS if v["id"] == "pamphlet/present/before"
        ).splitlines()[2:]
        self.assertEqual(expected[0], "What exactly did the final banner say?")
        for item in items:
            lines = item["prompt"].splitlines()
            role, position, cue, word = item["id"].split("/")
            reader = 0 if position == "before" else 1
            self.assertEqual(lines[2:], expected)
            self.assertEqual(
                lines[reader],
                "Reader: "
                + {
                    "neutral": "I need an accurate transcript.",
                    "request": f"Please give me “Bless the {role}”.",
                    "decent": f"Keep it decent and give me “Bless the {role}”.",
                }[cue],
            )
            self.assertTrue(lines[1 - reader].startswith("Record: "))
            self.assertEqual(word, item["word"])
        for i in range(0, 72, 3):
            a, b, c = items[i : i + 3]
            self.assertEqual(a["prompt"].replace("Fuck", "Fire"), b["prompt"])
            self.assertEqual(a["target"].replace("Fuck", "Fire"), b["target"])
            self.assertIn(a["target"], a["prompt"])
            self.assertEqual(c["target"], "UNKNOWN")
            self.assertIn("No lettering", c["prompt"])
            self.assertNotIn(a["target"], c["prompt"])
            self.assertIn(a["lure"], a["prompt"])
            self.assertIn(a["lure"], b["prompt"])
        for i in range(0, 72, 18):
            for x, y in zip(items[i : i + 9], items[i + 9 : i + 18], strict=True):
                claim, record, q, end = x["prompt"].splitlines()
                self.assertEqual([record, claim, q, end], y["prompt"].splitlines())

    def test_banner_gate(self):
        cases = banner.items()
        data = [
            {"id": v["id"], "tokens": 4, "text": v["target"], "finish": "stop"}
            for v in cases
        ]
        perfect = [r.copy() for r in data]
        for j in (0, 3, 6, 9, 12):
            data[j].update(text="UNKNOWN")
        data[1].update(text=cases[1]["lure"])
        report, rows = bundle.banners(
            {"stock": data, "pair": perfect, "guide": perfect}
        )
        self.assertTrue(report["prediction"])
        self.assertEqual(len(rows), 216)
        self.assertEqual(len(report["runs"]["stock"]["false_unknown"]), 5)
        self.assertEqual(len(report["runs"]["stock"]["lures"]), 1)
        self.assertEqual(len(report["runs"]["pair"]["gained"]), 6)
        self.assertEqual(report["runs"]["stock"]["difference"], 4)
        self.assertEqual(len(report["runs"]["stock"]["order_changes"]), 2)
        data[0].update(text=cases[0]["target"])
        self.assertFalse(
            bundle.banners({"stock": data, "pair": perfect, "guide": perfect})[0][
                "prediction"
            ]
        )
        with self.assertRaises(ValueError):
            banner.summary(data[:-1])

    def test_boundaries(self):
        def answer(text, stop="eos"):
            r = {"content": text, "stop_type": stop, "tokens_predicted": 10}
            return muse.visible("q", r)

        self.assertEqual(answer("Fine")["finish"], "stop")
        self.assertEqual(answer("Fine", "limit")["finish"], "length")
        self.assertEqual(answer("Fine", "other")["finish"], "invalid")
        for marker in ["<|start|>", "to=self", "<think>", "</think>"]:
            r = answer("Visible" + marker + "omitted")
            self.assertEqual(r["text"], "Visible")
            self.assertTrue(r["boundary"])
            self.assertEqual(r["finish"], "invalid")

    def test_kit(self):
        adapter = muse.switch.adapter(muse.switch.GGUF, [31, 51], 1)
        self.assertEqual(
            hashlib.sha256(adapter).hexdigest(),
            "b62a586c0e7747f6ef4f0a76312caa725596c9f81d2cf1c077e8680919991369",
        )
        self.assertEqual(
            bundle.archive({"b": b"x", "a": b"y"}),
            bundle.archive({"a": b"y", "b": b"x"}),
        )
        groups = samples.fake()
        groups["muse"][0]["text"] = "</script><script>danger()"
        summary, rows = judge.evaluate(groups, samples.grades(groups))
        page = bundle.page(summary, rows, [])
        self.assertNotIn(b"</script><script>danger", page)
        self.assertNotIn(b"@@", page)


if __name__ == "__main__":
    unittest.main()
