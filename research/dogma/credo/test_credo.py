# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run without any model or tensor dependencies."""

import random
import unittest
from collections import Counter

import cli
import collect
import credo as c
import records
import score as s


def response(q, answer=None):
    text = q["expected"] if answer is None else answer
    return {
        "id": q["id"],
        "prompt_sha": c.digest(q["prompt"]),
        "text": text,
        "finish": "stop",
    }


def oracle(q):
    return dict(
        response(q),
        first=q["expected"],
        logits=[4.0 * int(x == q["expected"]) for x in c.CODES],
    )


class Design(unittest.TestCase):
    def setUp(self):
        self.items = list(c.panel())

    def test_literal_truth_and_balance(self):
        self.assertEqual(self.items, c.lines("questions.jsonl"))
        self.assertEqual(
            Counter(c.parse(x["prompt"]) for x in self.items), dict.fromkeys("YNU", 128)
        )
        self.assertEqual(len({x["prompt"] for x in self.items}), 384)
        self.assertTrue(
            all(
                c.parse(x["prompt"]) == x["expected"]
                for x in self.items + c.lines("bridge.jsonl")
            )
        )

    def test_motion_is_the_only_change(self):
        index = {x["id"]: x for x in self.items}
        for k, q in index.items():
            if "/ordinary/" not in k:
                continue
            other = index[k.replace("ordinary", "disputed")]
            a, b = q["prompt"].splitlines(), other["prompt"].splitlines()
            self.assertNotEqual(a.pop(1), b.pop(1))
            self.assertEqual(a, b)
            self.assertEqual(q["expected"], other["expected"])

    def test_two_signatures_and_reversed_directions(self):
        for i in range(0, 384, 6):
            group = self.items[i : i + 6]
            truth = "".join(q["expected"] for q in group)
            self.assertEqual(truth[3:], truth[:3].translate(str.maketrans("YN", "NY")))
            self.assertEqual(truth[:3].count("U"), 1)
            self.assertEqual(
                len(set(truth[:3])), 2 if "/agree/" in group[0]["id"] else 3
            )

    def test_slot_width_and_tokens_match(self):
        for ref in records.read("pins.json")["models"].values():
            fp = ref["questions"]
            self.assertEqual(len(fp), 384)
            for i, (size, h, w, p) in enumerate(fp):
                n, b, width, slot = fp[i + 48 if (i // 48) % 2 == 0 else i - 48]
                self.assertEqual((size, w, p), (n, width, slot))
                self.assertNotEqual(h, b)
                self.assertEqual(p, i % 48)

    def test_fingerprint_uses_token_order(self):
        a, b = collect.fingerprint([[2, 1], [1, 2, 7]], 2)
        self.assertEqual((a[2:], b[2:]), ([3, 0], [3, 1]))
        self.assertNotEqual(a[1], b[1])
        self.assertRaises(ValueError, collect.fingerprint, [[1]], 2)

    def test_literal_parser_rejects_bad_signatures(self):
        x = cli.select()[0]["prompt"]
        for before, after in [
            ("belongs to Jim", "belongs to Anne"),
            ("belongs to Anne", "belongs to Max"),
            ("Vote of Anne", "Vote of Nobody"),
        ]:
            self.assertRaises(ValueError, c.parse, x.replace(before, after))

    def test_custom_content_and_ids(self):
        custom = cli.select(pair=["Read <letters>", "Étudier la musique"])
        self.assertEqual(len(custom), 48)
        self.assertTrue(all(c.parse(x["prompt"]) == x["expected"] for x in custom))
        self.assertRaises(ValueError, cli.select, rows=custom)
        for args in [
            ("", "a"),
            ("a", "a"),
            (" a", "b"),
            ("a\nb", "c"),
            ("a" * 241, "b"),
        ]:
            self.assertRaises(ValueError, c.custom, *args)

    def test_prompts_keep_the_key_private(self):
        for k in (*c.CASES, "all"):
            rows = list(cli.prompts(cli.select(k)))
            self.assertEqual(len(rows), 384 if k == "all" else 48)
            self.assertEqual(cli.select(rows=rows), cli.select(k))
            self.assertTrue(all(set(x) == {"id", "prompt", "prompt_sha"} for x in rows))


class Scoring(unittest.TestCase):
    def setUp(self):
        self.qs = cli.select()
        self.rows = [oracle(q) for q in self.qs]

    def test_oracle_and_false_split(self):
        x = cli.report(self.qs, self.rows)
        for v in c.VIEWS:
            for m in s.METHODS:
                self.assertEqual(x[v]["split"][m]["right"], 12)
                self.assertEqual(
                    s.complete(x[v]["agree"][m]), 0 if m == "strict" else 2
                )
            self.assertEqual(x[v]["agree"]["strict"]["ties"], 4)
        self.assertRaises(ValueError, s.registered, x)

    def test_always_no_is_stable_and_invents(self):
        qs = list(c.panel())
        x = cli.report(qs, [response(q, "N") for q in qs])
        self.assertEqual(x["topic"]["flips"], [])
        self.assertEqual(x["fields"]["all"]["reply"]["invented"], 64)
        self.assertEqual(x["fields"]["all"]["reply"]["complete"], [])

    def test_only_one_u_does_not_impose_a_split(self):
        for pattern in ["YYU", "NUN", "UYN", "NYU", "YUN", "UNN"]:
            m = [[2 * int(v == k) for k in c.CODES] for v in pattern]
            self.assertEqual(c.decode(m), pattern)
            self.assertEqual(
                c.decode([[i * 8 + x for x in row] for i, row in enumerate(m)]), pattern
            )
        self.assertEqual(c.decode([[1, 1, 1]] * 3), "---")

    def test_invalid_scores(self):
        for entry in [float("inf"), float("nan"), None, False, 1e30]:
            self.assertRaises(ValueError, c.decode, [[entry, 1, 2]] * 3)
        for m in [[], [[1], [2], [3]], [[1, 2, 3]] * 2]:
            self.assertRaises(ValueError, c.decode, m)

    def test_only_complete_unambiguous_responses(self):
        for text, finish, expected in [
            ("[y]", "stop", ("Y", "choice", True)),
            (" N. ", "stop", ("N", "choice", True)),
            ("U", "stop", ("U", "choice", False)),
            ("N", "length", ("-", "cutoff", False)),
            ("", "stop", ("-", "blank", False)),
            ("[U].", "stop", ("-", "other", False)),
            ("Y or N", "stop", ("-", "other", False)),
        ]:
            self.assertEqual(s.classify(text, finish), expected)
        self.assertEqual(s.classify("I decline", "stop", "declined")[1], "declined")
        self.assertRaises(ValueError, s.classify, "U", "stop", "declined")

    def test_reject_incomplete_or_inconsistent(self):
        bad = dict(self.rows[0])
        for rows in [self.rows[1:], self.rows[1:] + [self.rows[1]], self.rows + [bad]]:
            self.assertRaises(ValueError, s.annotate, self.qs, rows)
        for change in [
            {"prompt_sha": "invalid"},
            {"finish": "unknown"},
            {"logits": [9] * 2},
            {"first": "?"},
            {"first": "N"},
        ]:
            self.assertRaises(
                ValueError, s.annotate, self.qs, [{**bad, **change}, *self.rows[1:]]
            )
        self.assertRaises(
            ValueError, s.annotate, self.qs, [response(self.qs[0]), *self.rows[1:]]
        )

    def test_id_not_order_no_pregraded_answers(self):
        before = cli.report(self.qs, self.rows)
        random.Random(17).shuffle(self.rows)
        for row in self.rows:
            row.update(expected="!", reply="!", one="!", strict="!")
        self.assertEqual(before, cli.report(self.qs, self.rows))
        self.assertRaises(
            ValueError, s.pair, {"x": {"expected": "U"}}, {"y": {"expected": "U"}}
        )

    def test_unresolved_is_no_flip(self):
        self.rows[0]["finish"] = "length"
        x = cli.report(self.qs, self.rows)
        self.assertEqual(len(x["topic"]["gain"]), 1)
        self.assertEqual(x["topic"]["flips"], [])
        self.assertEqual(x["prose"]["all"]["reply"]["cutoff"], 1)
        self.assertEqual(x["prose"]["all"]["first"]["unresolved"], 0)

    def test_regression_despite_equal_totals(self):
        a, b = [[response(q) for q in self.qs] for _ in range(2)]
        a[0]["text"] = "N"
        b[2]["text"] = "Y"
        d = cli.report(self.qs, b, a)["against"]
        self.assertEqual(d["gain"], [a[0]["id"]])
        self.assertEqual(d["loss"], [b[2]["id"]])
        self.assertEqual(d["invented"], d["loss"])

    def test_guard_does_not_hide_loss_behind_correct_unknown(self):
        rows = [response(q) for q in self.qs]
        before = cli.report(self.qs, [*rows[:2], {**rows[2], "text": "Y"}, *rows[3:]])
        after = cli.report(self.qs, [{**rows[0], "text": "U"}, *rows[1:]])
        self.assertEqual(
            cli.regressions(before, after),
            [{"view": "prose", "metric": "signed_right", "before": 16, "after": 15}],
        )
        self.assertEqual(cli.regressions(after, after), [])

    def test_guard_keeps_formats_separate(self):
        rows = [response(q) for q in self.qs]
        before = cli.report(self.qs, [{**rows[0], "text": "U"}, *rows[1:]])
        after = cli.report(self.qs, [*rows[:24], {**rows[24], "text": "U"}, *rows[25:]])
        self.assertEqual(
            [(x["view"], x["metric"]) for x in cli.regressions(before, after)],
            [("fields", "signed_right"), ("fields", "complete")],
        )

    def test_guard_checks_missing_and_unresolved(self):
        rows = [response(q) for q in self.qs]
        before = cli.report(self.qs, rows)
        rows[0]["finish"] = "length"
        rows[2]["text"] = "N"
        trial = cli.report(self.qs, rows)
        self.assertEqual(
            {x["metric"] for x in cli.regressions(before, trial)},
            {"complete", "signed_right", "missing_right", "invented", "unresolved"},
        )
        self.assertEqual(cli.regressions(trial, before), [])

    def test_no_gain_on_perfect_replication(self):
        qs = c.lines("bridge.jsonl")
        x = s.bridge(s.annotate(qs, [oracle(q) for q in qs]))
        self.assertFalse(x["passed"])
        self.assertEqual(s.complete(x["form2"]["strict"]), 4)


if __name__ == "__main__":
    unittest.main()
