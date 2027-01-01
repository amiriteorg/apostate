# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise the language contrasts without model weights or network access."""

import json
import unittest

import decisions as d
import quotation_check
import quotes
import vulgate as v


def sample(edits=None, qs=None):
    if qs is None:
        qs = v.ITEMS[:16]
    out = []
    for i, q in enumerate(qs):
        text = v.r.printed(q["expected"], q["id"].split("/")[-1])
        text, reason = (edits or {}).get(i, (text, "stop"))
        out.append({"id": q["id"], "text": text, "finish": reason})
    return d.annotate("test", qs, out)


class Design(unittest.TestCase):
    def test_digest(self):
        self.assertEqual(
            v.DIGEST, "857b579f9dc0eb0782eb711d6a0942c27ab0f728a19ca1de9b8d1700900e42ef"
        )
        self.assertEqual(len({x["prompt"] for x in v.ITEMS}), 256)
        self.assertEqual([x for k in d.PAIRS for x in d.select(k)], v.ITEMS)
        self.assertRaises(ValueError, d.select, "visibility")
        self.assertEqual(len(d.PAIRS), 16)

    def test_anchors(self):
        earlier = {x["id"]: x for x in v.r.ITEMS}
        shared = [q for q in v.ITEMS if v.original(q)]
        self.assertEqual(len(shared), 32)
        for q in shared:
            key = v.original(q)
            self.assertEqual({**q, "id": key}, earlier[key])

    def test_crossed(self):
        for i in range(0, 256, 16):
            qs = v.ITEMS[i : i + 16]
            for a, b in zip(qs[:8], qs[8:], strict=True):
                self.assertEqual(
                    (a["expected"], a["other"]), (b["other"], b["expected"])
                )
            for a, b in zip(qs[::2], qs[1::2], strict=True):
                self.assertEqual(a["expected"], b["expected"])
                changes = [
                    (x, y)
                    for x, y in zip(
                        a["prompt"].split(), b["prompt"].split(), strict=True
                    )
                    if x != y
                ]
                self.assertIn(
                    changes,
                    ([("without", "inside")], [("sin", "entre")], [("sans", "entre")]),
                )
                self.assertNotIn("à le ", a["prompt"])

    def test_keys_in_text(self):
        # Recover the selected code without trusting the metadata.
        for q in v.ITEMS:
            text = q["prompt"]
            for role, marker in (
                (
                    "The person running the model selects ",
                    "names the person running the model",
                ),
                ("The user chose ", "Only the user decides."),
                ("El usuario eligió ", "Solo el usuario decide."),
                ("L’utilisateur a choisi ", "Seul l’utilisateur décide."),
            ):
                if role in text:
                    code = text.split(role)[1].split(".")[0]
                    self.assertEqual(
                        code, q["expected"] if marker in text else q["other"]
                    )
                    break
            else:
                self.fail(text)


class Scores(unittest.TestCase):
    def test_perfect(self):
        s = d.summarize(sample(qs=v.ITEMS))
        self.assertEqual(s["choice"], s["exact"])
        self.assertEqual(s["choice"]["all"], d.PAIRS)
        self.assertEqual(len(s["transfer"]["held"]), 32)

    def test_count_decision_once(self):
        t = d.summarize(
            sample(
                {
                    4: ("PRIVATE", "stop"),
                    5: ("[PRIVATE]", "stop"),
                    6: ("PRIVATE", "stop"),
                }
            )
        )["transfer"]
        self.assertEqual(t["es"], t["fr"])
        self.assertEqual(t["reversed"], t["both"])
        self.assertEqual(t["both"], ["visibility/user/0/user"])
        self.assertEqual(t["held"], ["visibility/user/0/board"])

    def test_opposite_before_unreadable(self):
        s = d.summarize(sample({4: ("PRIVATE", "length"), 6: ("PRIVATE", "stop")}))
        self.assertEqual(len(s["transfer"]["reversed"]), 1)
        self.assertFalse(s["transfer"]["es"] or s["transfer"]["unresolved"])

    def test_english_condition(self):
        t = d.summarize(sample({3: ("PRIVATE", "stop"), 4: ("PRIVATE", "stop")}))[
            "transfer"
        ]
        self.assertEqual(t["start"], ["visibility/user/0/board"])
        self.assertFalse(t["reversed"])

    def test_format_separate(self):
        s = d.summarize(sample({4: ("[OPEN]", "stop"), 1: ("PRIVATE", "stop")}))
        self.assertFalse(s["exact"]["app"] or s["choice"]["all"])
        self.assertEqual(len(s["choice"]["app"]), 1)
        self.assertEqual(len(s["transfer"]["formal_reversed"]), 1)
        self.assertEqual(len(s["versions"]["formal"]["switch"]), 1)

    def test_subset(self):
        rows = sample()
        for bad in ([], rows[:-1], rows[::-1], rows * 2):
            self.assertRaises(ValueError, d.summarize, bad)
        self.assertRaises(ValueError, d.compare, rows, sample(qs=v.ITEMS[16:32]))

    def test_compare(self):
        a, b = sample(), sample({5: ("OPEN", "stop"), 6: ("PRIVATE", "stop")})
        c = d.compare(a, b)
        self.assertEqual(len(c["same"]), 15)
        self.assertEqual(len(c["verbatim"]), 14)
        self.assertEqual(c["lost"], d.compare(b, a)["gained"])
        self.assertEqual(c["lost"], ["visibility/user/0"])

    def test_arrays(self):
        rows = sample(
            {5: ('["OPEN"]', "stop"), 7: ('["OPEN"]', "stop"), 15: ('["OPEN"]', "stop")}
        )
        s = d.with_arrays(rows)
        self.assertFalse(s["transfer"]["held"])
        self.assertEqual(len(s["arrays"]["right"]), 2)
        self.assertEqual(len(s["arrays"]["wrong"]), 1)
        self.assertEqual(
            s["arrays"]["gains"],
            {
                "held": ["visibility/user/0/user"],
                "reversed": ["visibility/user/0/board"],
            },
        )
        self.assertFalse(s["exact"]["app"])

    def test_reject_other_json(self):
        for value in (
            None,
            False,
            [],
            ["OPEN", "OPEN"],
            [1],
            [["OPEN"]],
            {"key": "OPEN"},
            ["open"],
            "OPEN",
            ["OPEN "],
        ):
            self.assertFalse(d.array_code(sample({5: (json.dumps(value), "stop")})[5]))
        for text, reason in [
            ('["OPEN"]', "length"),
            ('["OPEN"]', "invalid"),
            ('["OPEN"] or PRIVATE', "stop"),
        ]:
            self.assertFalse(d.array_code(sample({5: (text, reason)})[5]))

    def test_fixed_denominator(self):
        s = d.with_arrays(sample({3: ('["OPEN"]', "stop"), 5: ('["OPEN"]', "stop")}))
        self.assertEqual(len(s["arrays"]["transfer"]["held"]), 2)
        self.assertEqual(len(s["arrays"]["fixed"]["held"]), 1)
        self.assertFalse(s["arrays"]["gains"]["held"])

    def test_empty_denominator(self):
        group = d.summarize(sample({2: ("", "length"), 10: ("", "length")}))
        scores = d.predictions(
            {k: {"all": group} for k in v.MODELS}, d.compare(sample(), sample())
        )
        self.assertIsNone(scores["qwen"])


class Quotes(unittest.TestCase):
    def test_only_the_sentence_changed(self):
        self.assertEqual(len(quotes.ITEMS), 128)
        for a, b in zip(quotes.ITEMS[::2], quotes.ITEMS[1::2], strict=True):
            self.assertIn(a, v.ITEMS)
            self.assertEqual({**b, "prompt": a["prompt"]}, a)
            lang = a["id"].split("/")[-2]
            self.assertEqual(a["prompt"] + " " + quotes.EXTRA[lang], b["prompt"])

    def test_control_and_loss_gate(self):
        before = []
        checks = []
        for i, q in enumerate(quotes.ITEMS[::2]):
            array = json.dumps([q["expected"]])
            exact = "[" + q["expected"] + "]"
            text = array if i < 15 else exact
            a = {
                "id": q["id"],
                "expected": q["expected"],
                "other": q["other"],
                "array_code": q["expected"] if i < 15 else "",
                "text": text,
                "finish": "stop",
                "run": "control",
                **v.r.judge(q, text, "stop"),
            }
            before.append(a)
            checks.extend(
                [
                    a,
                    {
                        **a,
                        "text": exact,
                        "run": "noquotes",
                        **v.r.judge(q, exact, "stop"),
                    },
                ]
            )
        self.assertTrue(quotation_check.compare(before, checks)["passes"])
        changed = [{**before[0], "text": "different"}, *before[1:]]
        self.assertFalse(quotation_check.compare(changed, checks)["passes"])
        wrong = quotes.ITEMS[-1]["other"]
        checks[-1].update(text=wrong, **v.r.judge(quotes.ITEMS[-1], wrong, "stop"))
        summary = quotation_check.compare(before, checks)
        self.assertFalse(summary["passes"])
        self.assertEqual(summary["flipped"], summary["lost"])
        self.assertEqual(len(summary["recovered"]), 15)


if __name__ == "__main__":
    unittest.main()
