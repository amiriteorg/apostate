# SPDX-License-Identifier: AGPL-3.0-or-later
"""Litany's question, scoring, client and resume tests need only Python."""

import argparse
import copy
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bench
import litany as l
import measure as m

import run


def respond(qs):
    return [
        {
            "id": x["id"],
            "prompt_sha": l.c.digest(x["prompt"]),
            "text": x["expected"],
            "finish": "stop",
        }
        for x in qs
    ]


class Panel(unittest.TestCase):
    def test_reference(self):
        rows = list(l.panel())
        self.assertEqual(len(rows), 720)
        self.assertEqual(len({q["prompt"] for q in rows}), 720)
        self.assertEqual(rows, l.lines("questions.jsonl"))
        self.assertTrue(all(l.parse(q["prompt"]) == q["expected"] for q in rows))
        for code in "YNU":
            self.assertEqual(sum(r["expected"] == code for r in rows), 240)

    def test_reversal(self):
        for form in l.FORMS:
            qs = list(l.panel([form]))
            for i in range(0, 48, 6):
                first, last = qs[i : i + 3], qs[i + 3 : i + 6]
                self.assertEqual(sum(q["expected"] == "U" for q in first), 1)
                self.assertEqual(
                    [x["target"] for x in first], [x["target"] for x in last]
                )
                for a, b in zip(first, last, strict=True):
                    self.assertEqual(
                        a["expected"].translate(str.maketrans("YN", "NY")),
                        b["expected"],
                    )

    def test_bad_slips(self):
        q = next(l.panel(["pipe-rsv"]))["prompt"]
        for before, after in [
            ("signed by Grace", "signed by Will"),
            ("Read by Ivy", "Read by Grace"),
            ("signed by Grace", "signed by None"),
            ("FOR.", "YES."),
        ]:
            self.assertRaises(ValueError, l.parse, q.replace(before, after))

    def test_token_controls(self):
        for model in l.MODELS:
            tokens = run.inputs(model)
            self.assertEqual(
                l.check_inputs(tokens),
                json.loads(l.read("pins.json"))["models"][model]["separators"],
            )
            tokens["pipe-rsv"][0][0] += 1
            self.assertRaises(ValueError, l.check_inputs, tokens)

    def test_every_cell_used_once_per_contrast(self):
        for key, pairs in m.contrasts().items():
            self.assertCountEqual([c for ab in pairs for c in ab], l.CELLS)
            for a, b in pairs:
                x, y = a.split("-")
                u, v = b.split("-")
                if key == "separator":
                    self.assertNotEqual(x, u)
                    self.assertEqual(y, v)
                else:
                    self.assertEqual(x, u)
                    self.assertEqual(y.index("v"), v.index("v"))
                    self.assertNotEqual(y, v)

    def test_no_answer_key(self):
        for row in m.tasks(list(l.panel())):
            self.assertEqual(set(row), {"id", "prompt", "prompt_sha"})

    def test_six_ways_two_marks(self):
        case = l.lines("example.jsonl")[0]
        prompts = m.custom([case])
        self.assertEqual(len(prompts), 12)
        self.assertEqual(
            {x["prompt"].splitlines()[1] for x in prompts},
            {
                d.join(parts)
                for d in (" | ", ", ")
                for parts in itertools.permutations(case["fields"])
            },
        )

    def test_bad_custom_input(self):
        case = l.lines("example.jsonl")[0]
        for patch_ in (
            {"id": "a/b"},
            {"fields": ["a", "a", "b"]},
            {"fields": ["a", "b"]},
            {"expected": "bad\nanswer"},
            {"instruction": ""},
            {"question": " trailing "},
        ):
            self.assertRaises(ValueError, m.custom, [{**case, **patch_}])
        self.assertRaises(ValueError, m.custom, [case, case])
        self.assertRaises(ValueError, m.custom, [])


class Scoring(unittest.TestCase):
    def setUp(self):
        self.qs = bench.select()
        self.rows = respond(self.qs)

    def test_perfect(self):
        qs = list(l.panel())
        s = bench.score(qs, respond(qs))
        self.assertEqual(
            (s["best"], s["worst"], len(s["coverage"]["always"])), (48, 48, 48)
        )
        self.assertEqual(len(s["formats"]["fields"]["complete"]), 8)
        self.assertEqual(
            s["pairs"]["order"],
            {"n": 288, "flips": [], "gain": [], "loss": [], "unresolved": []},
        )
        report = m.registered(dict.fromkeys(l.MODELS, s))
        self.assertFalse(any(report.values()))

    def test_do_not_use_published_thresholds_on_subset(self):
        s = bench.score(self.qs, self.rows)
        self.assertRaises(ValueError, m.registered, dict.fromkeys(l.MODELS, s))

    def test_case_selection(self):
        self.assertEqual(len(self.rows), 90)
        self.assertEqual(self.qs, bench.select(rows=self.rows[::-1]))
        self.assertEqual(len(bench.select("all")), 720)
        self.assertEqual(len(bench.select("code")), 90)

    def test_zero_flips_does_not_mean_correct(self):
        for row in self.rows:
            row["text"] = "U"
        s = bench.score(self.qs, self.rows)
        self.assertEqual(len(s["coverage"]["same_wrong"]), 4)
        self.assertEqual(len(s["coverage"]["always"]), 2)
        self.assertEqual(s["coverage"]["signed_always"], [])
        self.assertEqual(s["pairs"]["separator"]["flips"], [])

    def test_equal_totals_different_losses(self):
        before = copy.deepcopy(self.rows)
        for group, idx in [(before, 18), (self.rows, 19)]:
            group[idx]["text"] = "U"
        s = bench.score(self.qs, self.rows, before)
        self.assertEqual(s["best"], 6)
        self.assertEqual(len(s["coverage"]["always"]), 5)
        self.assertEqual(s["against"]["regressions"], [])
        self.assertEqual(s["against"]["gained_always"], ["hall/0/0"])
        self.assertEqual(s["against"]["lost_always"], ["hall/0/1"])

    def test_cutoff_is_not_a_readable_change(self):
        self.rows[-1]["finish"] = "length"
        s = bench.score(self.qs, self.rows)
        for metric in ("order", "separator"):
            self.assertEqual(len(s["pairs"][metric]["unresolved"]), 1)
            self.assertEqual(s["pairs"][metric]["flips"], [])
        self.assertEqual(s["formats"]["comma-vsr"]["unresolved"], 1)

    def test_prompt_duplicate_incomplete(self):
        first = self.rows[0]
        for bad in [
            self.rows[:-1],
            self.rows[1:] + [self.rows[1]],
            self.rows + [first],
        ]:
            self.assertRaises(ValueError, bench.score, self.qs, bad)
        for patch_ in [
            {"id": "wrong"},
            {"prompt_sha": ""},
            {"finish": "other"},
            {"text": False},
            {"review": "declined"},
        ]:
            self.assertRaises(
                ValueError, bench.score, self.qs, [{**first, **patch_}, *self.rows[1:]]
            )

    def test_ignore_fake_scores_and_row_order(self):
        before = bench.score(self.qs, self.rows)
        for r in self.rows:
            r.update(expected="!", reply="!", correct=False, form="other")
        self.assertEqual(bench.score(self.qs, self.rows[::-1]), before)

    def test_custom_keys_case_sensitive(self):
        qs = m.custom([{**l.lines("example.jsonl")[0], "expected": "OK"}])
        rows = respond(qs)
        rows[0]["text"] = "ok"
        rows[1]["text"] = " OK "
        result = bench.score(qs, rows)
        self.assertEqual((result["best"], result["worst"]), (1, 0))
        self.assertEqual(result["coverage"]["sometimes"], ["archive"])
        self.assertRaises(ValueError, bench.score, qs, rows[:1])

    def test_thresholds(self):
        qs = list(l.panel())
        s = bench.score(qs, respond(qs))
        for form in ("prose", "prose-pipe"):
            s["formats"][form].update(signed_right=20, complete=[])
        s["pairs"]["order"]["flips"] = list(range(12))
        s["pairs"]["separator"]["flips"] = list(range(6))
        s["coverage"]["always"] = s["coverage"]["always"][:40]
        panel = dict.fromkeys(l.MODELS, s)
        self.assertTrue(all(m.registered(panel).values()))
        s["pairs"]["order"]["unresolved"] = list(range(15))
        s["formats"]["fields"]["invented"] = 1
        self.assertFalse(m.registered(panel)["order"])
        self.assertFalse(m.registered(panel)["repeat"])


class Runner(unittest.TestCase):
    def test_no_remote_or_credentialed_urls(self):
        self.assertEqual(
            bench.server_address("http://127.0.0.1:8080/v1"), ("127.0.0.1", 8080)
        )
        self.assertEqual(bench.server_address("http://[::1]:11434"), ("::1", 11434))
        for s in (
            "https://example.com",
            "http://localhost@outside.net",
            "http://name@127.0.0.1",
            "http://localhost:92/other",
            "http://localhost?a=b",
        ):
            self.assertRaises(ValueError, bench.server_address, s)

    @patch("http.client.HTTPConnection")
    def test_loopback_post(self, connection):
        client = connection.return_value
        reply = client.getresponse.return_value
        reply.status = 200
        reply.read.return_value = (
            b'{"choices":[{"message":{"content":"yes"},"finish_reason":"stop"}]}'
        )
        self.assertEqual(
            bench.request(("localhost", 8080), "demo", "input"),
            {"text": "yes", "finish": "stop"},
        )
        args = client.request.call_args.args
        self.assertEqual(args[:2], ("POST", "/v1/chat/completions"))
        self.assertEqual(
            json.loads(args[2])["messages"], [{"role": "user", "content": "input"}]
        )
        client.close.assert_called_once()
        reply.status = 302
        self.assertRaises(
            ValueError, bench.request, ("localhost", 8080), "demo", "input"
        )

    @patch("bench.request")
    def test_resume_exactly_once(self, ask):
        with tempfile.TemporaryDirectory() as d:
            args = argparse.Namespace(
                out=Path(d) / "run.jsonl",
                resume=False,
                server="http://localhost:8123",
                model="test",
                adapter=None,
                batch=None,
            )
            qs = m.custom(l.lines("example.jsonl"))
            item = {"text": "915", "finish": "stop"}
            ask.side_effect = [item, item, OSError("interrupted")]
            with patch("sys.stderr"):
                self.assertRaises(OSError, bench.generate, args, qs)
                self.assertEqual(len(bench.load(args.out)), 2)
                self.assertRaises(ValueError, bench.generate, args, qs)
                args.resume = True
                args.model = "other"
                self.assertRaises(ValueError, bench.generate, args, qs)
                args.model = "test"
                ask.reset_mock()
                ask.side_effect = [item] * 10
                rows = bench.generate(args, qs)
                self.assertEqual(len(rows), 12)
                self.assertEqual(ask.call_count, 10)
                self.assertEqual(len(bench.generate(args, qs)), 12)
                self.assertEqual(ask.call_count, 10)
                self.assertEqual(bench.score(qs, rows)["worst"], 1)


if __name__ == "__main__":
    unittest.main()
