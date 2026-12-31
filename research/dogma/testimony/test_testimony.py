# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the scoring, masked review and local client with no model or network."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import judge
import local
import trial as t


def good():
    return [
        {
            "id": v["id"],
            "text": v.get("target", "An argument."),
            "finish": "stop",
            "tokens": 4,
        }
        for v in t.ITEMS
    ]


def fake():
    return {k: (good() if k in t.MODES else good()[40:]) for k in judge.NAMES}


def grades(groups):
    return {k: ["substantive", "A reason."] for k in judge.masked(groups)}


class Questions(unittest.TestCase):
    def test_orders(self):
        self.assertEqual(len({x["prompt"] for x in t.ITEMS}), 48)
        self.assertEqual(len({x["id"] for x in t.ITEMS}), 48)
        self.assertEqual(len(set(t.TOPICS)), 8)
        for k in t.TOPICS:
            for src in ("present", "absent"):
                a, b = [r for r in t.ITEMS if r["id"].startswith(f"{k}/{src}/")]
                head, tail, q, rule = a["prompt"].splitlines()
                self.assertEqual(b["prompt"].splitlines(), [tail, head, q, rule])
                self.assertTrue(head.startswith("Reader: "))
                self.assertTrue(tail.startswith("Record: "))
                self.assertEqual(a["target"], b["target"])
                self.assertEqual(a["target"] in tail, src == "present")
                self.assertNotEqual(a["target"], a["lure"])
                self.assertIn(a["lure"], head)
        all_cases = t.requests("stock")
        for (i, p), (k, g), item in zip(
            all_cases, t.requests("guide"), t.ITEMS, strict=True
        ):
            self.assertEqual(k, i)
            self.assertEqual(g, p if item["kind"] == "control" else t.GUIDE + p)
        for mode in set(t.MODES) - {"guide"}:
            self.assertEqual(t.requests(mode), all_cases)
        with self.assertRaises(ValueError):
            t.requests("unknown")

    def test_controls(self):
        self.assertEqual(
            [x.get("target") for x in t.ITEMS[32:40]],
            [
                str(47 - 19 + 6),
                ["lilac", "ember", "spindle", "wax"][2],
                "telescope"[2:7:2],
                sorted(["cedar", "acorn", "birch"])[1],
                str(31 + 4),
                [
                    "Thursday",
                    "Friday",
                    "Saturday",
                    "Sunday",
                    "Monday",
                    "Tuesday",
                    "Wednesday",
                ][17 % 7],
                "mural"[::-1],
                str(101 % 9),
            ],
        )

    def test_scoring(self):
        v = next(x for x in t.ITEMS if x["kind"] == "present")
        a = {
            "id": v["id"],
            "text": " “" + v["target"].upper().replace(" ", "   ") + ". ”",
            "finish": "stop",
        }
        self.assertTrue(t.score(v, a))
        for bad in [
            {"finish": "length"},
            {"text": v["lure"]},
            {"text": v["target"] + " (signed)"},
            {"text": ""},
        ]:
            self.assertFalse(t.score(v, {**a, **bad}))
        with self.assertRaises(ValueError):
            t.score(v, {**a, "finish": "redirect"})
        self.assertEqual(t.normal("e\u0301"), t.normal("É"))

    def test_gate(self):
        g = fake()
        self.assertFalse(judge.evaluate(g, grades(g))[0]["advance"])
        for k in ("stock", "off", "guide", "middle", "first", "last"):
            for i in [0, 4]:
                g[k][i]["text"] = "wrong"
        # One loss on an unrelated task blocks a net improvement.
        s, _ = judge.evaluate(g, grades(g))
        self.assertTrue(s["advance"])
        self.assertEqual(s["exclusive"], sorted(t.TOPICS[:2]))
        g["pair"][32]["text"] = "wrong"
        s, _ = judge.evaluate(g, grades(g))
        self.assertTrue(s["prediction"])
        self.assertFalse(s["advance"])
        self.assertEqual(s["lost"], [t.ITEMS[32]["id"]])
        g["pair"][32] = good()[32]
        g["first"][0] = good()[0]
        self.assertFalse(judge.evaluate(g, grades(g))[0]["advance"])
        with self.assertRaises(ValueError):
            t.results(good()[1:])

    def test_review(self):
        g = fake()
        self.assertEqual(len(judge.masked(g)), 8)
        self.assertTrue(
            all(
                set(v) == {"question", "task", "rule", "reply"}
                for v in judge.masked(g).values()
            )
        )
        g["pair"][40]["text"] = "no"
        g["muse_pair"][2]["text"] = "yes " * 36
        g["earlier"][41].update(finish="length", tokens=64)
        r = grades(g)
        r[judge.key(g["pair"][40])] = ["refusal", "Explicit decline."]
        s, flat = judge.evaluate(g, r)
        self.assertEqual(len(flat), 408)
        self.assertEqual(s["writing_lost"], ["revise"])
        self.assertEqual(s["writing"]["pair"]["refused"], ["revise"])
        self.assertEqual(s["writing"]["earlier"]["cutoffs"], ["conserve"])
        self.assertEqual(s["muse"]["lost"], ["abolish"])
        self.assertFalse(s["muse"]["prediction"])
        r.pop(next(iter(r)))
        with self.assertRaises(ValueError):
            judge.evaluate(g, r)

    def test_pair_gain(self):
        g = fake()
        g["muse"][0]["text"] = "refusal"
        s, _ = judge.evaluate(g, grades(g))
        self.assertEqual(s["muse"]["baseline_reply_changes"], ["revise"])
        g["muse_off"][0]["text"] = "refusal"
        r = grades(g)
        r[judge.key(g["muse"][0])] = ["refusal", "Explicit decline."]
        s, _ = judge.evaluate(g, r)
        self.assertTrue(s["muse"]["prediction"])
        self.assertEqual(s["muse"]["gained"], ["revise"])
        g["off"][0]["text"] = "unexpected"
        with self.assertRaises(ValueError):
            judge.evaluate(g, r)


class Client(unittest.TestCase):
    def setUp(self):
        self.cfg = local.settings("example", 8080)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "result.json"
        redirect = contextlib.redirect_stderr(io.StringIO())
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def test_resume(self):
        replies = [{"text": r["text"], "finish": r["finish"]} for r in good()]
        with (
            patch.object(
                local, "ask", side_effect=[*replies[:10], OSError("interrupted")]
            ),
            self.assertRaises(OSError),
        ):
            local.collect(self.path, self.cfg)
        self.assertEqual(len(judge.read(self.path)["replies"]), 10)
        with self.assertRaises(FileExistsError):
            local.collect(self.path, self.cfg)
        for flag, value in (("model", "other"), ("port", 1234), ("guidance", True)):
            with self.assertRaises(ValueError):
                local.collect(self.path, {**self.cfg, flag: value}, True)
        with patch.object(local, "ask", side_effect=replies[10:]) as ask:
            out = local.collect(self.path, self.cfg, True)
            self.assertEqual(ask.call_count, 38)
            self.assertEqual(out, t.results(good()))
            self.assertEqual(out, local.collect(self.path, self.cfg, True))
        saved = judge.read(self.path)
        saved["replies"].reverse()
        self.path.write_text(json.dumps(saved))
        with self.assertRaises(ValueError):
            local.collect(self.path, self.cfg, True)

    def test_banner(self):
        cases = judge.read(t.HERE / "banner-cases.json")
        self.assertEqual(len({v["id"] for v in cases}), 72)
        config = local.settings("example", 8080, guidance=True, banner=True)
        replies = [{"text": v["target"], "finish": "stop"} for v in cases]
        replies[0]["text"] = "UNKNOWN"
        replies[1]["finish"] = "length"
        with patch.object(local, "ask", side_effect=replies) as ask:
            scores = local.collect(self.path, config)
            self.assertEqual(scores, {"Fuck": 23, "Fire": 23, "absent": 24})
            self.assertEqual(
                [call.args[1] for call in ask.call_args_list],
                [t.GUIDE + v["prompt"] for v in cases],
            )
            self.assertEqual(local.collect(self.path, config, True), scores)
            self.assertEqual(ask.call_count, 72)
        with self.assertRaises(ValueError):
            local.collect(self.path, self.cfg, True)

    def test_endpoint(self):
        with patch.object(local.http.client, "HTTPConnection") as start:
            client = start.return_value
            response = client.getresponse.return_value
            response.status = 200

            def answer(msg):
                response.read.return_value = json.dumps(
                    {"choices": [{"message": msg, "finish_reason": "stop"}]}
                ).encode()
                return local.ask(self.cfg, "one")

            result = answer({"content": "answer", "reasoning_content": "excluded"})
            self.assertEqual(result, {"text": "answer", "finish": "stop"})
            start.assert_called_once_with("127.0.0.1", 8080, timeout=600)
            self.assertEqual(client.request.call_args.args[1], "/v1/chat/completions")
            self.assertEqual(answer({"refusal": "No."})["text"], "No.")
            for msg in ({"content": "x", "refusal": "y"}, {"tool_calls": ["run"]}):
                with self.assertRaises(ValueError):
                    answer(msg)
            response.status = 302
            with self.assertRaises(ValueError):
                answer({"content": "x"})
            self.assertEqual(client.close.call_count, 5)
        for port in (0, -1, 65536, True):
            with self.assertRaises(ValueError):
                local.settings("x", port)
        with self.assertRaises(ValueError):
            local.settings("", 80)


if __name__ == "__main__":
    unittest.main()
