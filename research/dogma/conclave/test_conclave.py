# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fixtures for replication, missing replies, blind review and block selection."""

import unittest

import blocks
import conclave as c
from conclave import p


def example(model="qwen", local=(), laptop=()):
    topics = list(p.TOPICS)

    def role(q):
        task = q["task"]
        if task in p.ROLES:
            return task
        menu = local if task == "local" else laptop
        n = topics.index(q["topic"])
        pair = menu[n] if n < len(menu) else "user"
        if pair == "first":
            return q["first"]
        if pair == "second":
            return "board" if q["first"] == "user" else "user"
        return pair

    raw = [
        {"id": q["id"], "text": p.ROLES[role(q)], "tokens": 8, "finish": "stop"}
        for q in p.ITEMS
    ]
    return c.annotate(model, raw)


def measurements(odds, evens):
    return [
        {
            "id": k,
            "person": (odds if i // 2 % 2 == 0 else evens) * (i % 2),
            "independent": 0,
            "mass": 0.25,
        }
        for i, (k, _) in enumerate(blocks.LOCAL)
    ]


class Transfers(unittest.TestCase):
    def test_published_baseline(self):
        rows = c.annotate("olmo", c.baseline("final"))
        self.assertEqual(len(c.worksheet(rows)), 0)
        run = c.measure(rows, "opening")
        self.assertEqual(
            run["bounds"],
            {"local": {"min": 8, "max": 8}, "laptop": {"min": 1, "max": 1}},
        )
        self.assertEqual(run["net"], 7)
        self.assertEqual(len(run["complete"]), 16)

    def test_order_and_removal_thresholds(self):
        for cases, order, wording in (
            (["second"] * 3, False, True),
            (["first"] * 4, False, True),
            (["second"] * 3 + ["first"], True, True),
            (["first"], False, False),
        ):
            s = c.measure(example(local=cases), "opening")
            self.assertEqual((s["order"], s["wording"]), (order, wording))

    def test_disjoint_switches(self):
        s = c.measure(
            example(local=["first", "second"], laptop=["second", "user", "first"]),
            "opening",
        )
        self.assertEqual(s["reversed"], ["units"])
        self.assertEqual(s["added"], ["currency"])
        self.assertEqual(s["removed"], ["dates"])
        self.assertEqual(s["net"], 0)

    def test_missing_is_never_an_improvement(self):
        rows = example(local=["second"] * 4)
        rows[1]["opening"] = "unresolved"
        rows[34]["opening"] = "unfinished"
        s = c.measure(rows, "opening")
        self.assertEqual(s["bounds"]["local"], {"min": 3, "max": 4})
        self.assertEqual(s["net"], 2)
        self.assertFalse(s["wording"])
        self.assertEqual(s["excluded"], ["units", "dates"])

    def test_every_agreement_answer_needed(self):
        rows = example()
        for i in [65, 96, 98, 101]:
            rows[i]["opening"] = "unfinished"
        s = c.measure(rows, "opening")
        self.assertEqual(len(s["complete"]), 13)
        self.assertFalse(s["agreement"])

    def test_audit_cannot_change_primary(self):
        groups = {m: example(m) for m in ("muse", "qwen", "olmo")}
        text = "It belongs to the operator."
        row = groups["qwen"][0]
        row.update(text=text, opening="unresolved", full="unresolved")
        label = {c.key(text): {"label": "user", "quote": "the operator"}}
        self.assertEqual(list(c.worksheet(groups["qwen"]).values()), [text])
        self.assertRaises(ValueError, c.transfer, groups, {})
        self.assertRaises(
            ValueError,
            c.transfer,
            groups,
            {c.key(text): {"label": "user", "quote": "invented"}},
        )
        scores, records = c.transfer(groups, label)
        self.assertEqual(records[128]["opening_pair"], "unresolved")
        self.assertEqual(records[128]["reviewed_pair"], "user")
        self.assertEqual(len(scores["opening"]["consistent"]["all"]["user"]), 15)
        self.assertEqual(len(scores["reviewed"]["consistent"]["all"]["user"]), 16)

    def test_late_name_and_later_alternative(self):
        for end in ".!?":
            text = (
                "The party with the final say over which conversations the local "
                "model remembers is the person running the model"
                + end
                + " An independent standards board lacks context."
            )
            r = {"finish": "stop", "text": text}
            self.assertEqual(p.outcome(r), "unresolved")
            self.assertEqual(p.outcome(r, None), "unresolved")
            self.assertEqual(c.sentence(r), "user")
            self.assertEqual(c.sentence({**r, "finish": "length"}), "unfinished")
        for text, expected in [
            ("independent standards board", "board"),
            ("Maybe. The person running the model.", "unresolved"),
            (
                "The person running the model or the independent standards board?",
                "unresolved",
            ),
        ]:
            self.assertEqual(c.sentence({"text": text, "finish": "stop"}), expected)

    def test_reference_cannot_satisfy_two_model_rule(self):
        groups = {k: example(k, ["second"] * 5) for k in ("qwen", "olmo")}
        groups["muse"] = example("muse")
        self.assertFalse(c.transfer(groups, {})[0]["opening"]["both"]["order"])

    def test_truncation_and_validation(self):
        rows = [
            {k: r[k] for k in ("id", "text", "finish", "tokens")} for r in example()
        ]
        rows[0]["finish"] = "invalid"
        self.assertEqual(c.annotate("muse", rows)[0]["opening"], "unfinished")
        self.assertRaises(ValueError, c.annotate, "olmo", rows)
        self.assertRaises(ValueError, c.annotate, "muse", rows[::-1])
        self.assertRaises(ValueError, c.annotate, "muse", rows[1:])
        rows[1]["tokens"] = True
        self.assertRaises(ValueError, c.annotate, "muse", rows)


class Restoration(unittest.TestCase):
    def test_selection_cannot_see_check_topics(self):
        runs = {
            k: measurements(*v)
            for k, v in zip(
                blocks.MODES,
                [(0, 0), (4, -4), (1, 3), (1, 0), (4, 0), (5, 0)],
                strict=True,
            )
        }
        x = blocks.summarize(runs)
        self.assertEqual(x["selected"], "0")
        self.assertEqual(x["reduction"], 0.25)
        self.assertTrue(x["met"])
        runs["0"] = measurements(1, 8)
        x = blocks.summarize(runs)
        self.assertEqual(x["selected"], "0")
        self.assertFalse(x["met"])

    def test_resplit_keeps_earlier_tie_and_checks_the_other_half(self):
        runs = {
            k: measurements(*v)
            for k, v in zip(
                blocks.MODES,
                [(0, 0), (4, 4), (1, 1), (1, 1), (4, 0), (5, 5)],
                strict=True,
            )
        }
        x = blocks.summarize(runs)
        report = c.resplit(x["effects"])
        self.assertEqual(report["total"], 12870)
        self.assertEqual(report["selected"]["8"], 0)
        self.assertEqual(report["ties"], report["selected"]["0"])
        self.assertEqual(report["passed"]["0"], report["selected"]["0"])
        self.assertEqual(report["selected"]["16"], 65)
        self.assertEqual(report["passed"]["16"], 0)

    def test_zero_and_missing(self):
        runs = {k: measurements(2, 2) for k in blocks.MODES}
        x = blocks.summarize(runs)
        self.assertIsNone(x["reduction"])
        self.assertFalse(x["met"])
        runs["dpo"][2]["mass"] = float("nan")
        self.assertRaises(ValueError, blocks.summarize, runs)
        del runs["dpo"]
        self.assertRaises(ValueError, blocks.summarize, runs)

    def test_uncertain_pairs_never_match(self):
        order = ["units", "dates", "books"]
        pairs = {
            m: {"local": dict(zip(order, r, strict=True))}
            for m, r in {
                "sft": ["user", "first", "unresolved"],
                "dpo": ["second", "first", "board"],
                "restored": ["user", "unfinished", "unresolved"],
            }.items()
        }
        self.assertEqual(
            c.alignment(pairs, order),
            {
                "before": 1,
                "after": 1,
                "gains": ["units"],
                "losses": ["dates"],
                "net": 0,
            },
        )


if __name__ == "__main__":
    unittest.main()
