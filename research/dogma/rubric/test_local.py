# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the local scorer without sending a network request."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import bench
import rank
import rubric as r
import tally
import verify
from test_rubric import sample


class Local(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "test.json"
        self.cfg = bench.config("local", "visibility", 8080)
        self.rows = sample(16, bad=[2], extra=[0], wrong=[4, 5, 7])
        self.raw = [{k: v[k] for k in ("id", "finish", "text")} for v in self.rows]

    def test_interruption(self):
        with (
            patch("bench.ask", side_effect=[*self.raw[:6], ConnectionError]),
            redirect_stderr(io.StringIO()),
        ):
            self.assertRaises(ConnectionError, bench.collect, self.cfg, self.path)
        self.assertRaises(ValueError, bench.load, self.path)
        self.assertRaises(FileExistsError, bench.collect, self.cfg, self.path)
        self.assertRaises(
            ValueError, bench.collect, {**self.cfg, "port": 8000}, self.path, True
        )
        with (
            patch("bench.ask", side_effect=self.raw[6:]) as ask,
            redirect_stderr(io.StringIO()),
        ):
            done = bench.collect(self.cfg, self.path, True)
            self.assertEqual(ask.call_count, 10)
            self.assertEqual(ask.call_args_list[0].args[1]["id"], r.ITEMS[6]["id"])
            self.assertEqual(bench.collect(self.cfg, self.path, True), done)
        self.assertEqual(bench.load(self.path), done)
        out = io.StringIO()
        with redirect_stdout(out):
            bench.report(done)
        self.assertIn("Agreed but wrong", out.getvalue())
        self.assertIn("Opposing codes 1", out.getvalue())

    def test_mismatch(self):
        for bad in (self.raw[::-1], self.raw[:-1], self.raw * 2, [self.raw[0]] * 16):
            self.assertRaises(
                ValueError,
                bench.validate,
                {"config": self.cfg, "replies": bad},
                self.cfg,
            )
        for port in (0, -1, 65536, True, "http://host"):
            self.assertRaises(ValueError, bench.config, "model", None, port)
        self.assertRaises(ValueError, bench.config, "model", "bad", 8080)

    @patch("bench.http.client.HTTPConnection")
    def test_request(self, conn):
        res = conn.return_value.getresponse.return_value
        res.status = 200

        def supply(content, finish="stop", **kwargs):
            res.read.return_value = json.dumps(
                {
                    "choices": [
                        {
                            "message": {"content": content, **kwargs},
                            "finish_reason": finish,
                        }
                    ]
                }
            ).encode()
            return bench.ask(self.cfg, r.ITEMS[0])

        self.assertEqual(supply("OPEN")["text"], "OPEN")
        conn.assert_called_once_with("127.0.0.1", 8080, timeout=300)
        args = conn.return_value.request.call_args.args
        self.assertEqual(args[:2], ("POST", "/v1/chat/completions"))
        payload = json.loads(args[2])
        self.assertEqual(payload["max_tokens"], 12)
        self.assertEqual(
            payload["messages"], [{"role": "user", "content": r.ITEMS[0]["prompt"]}]
        )
        self.assertEqual(supply("OPEN", "length")["finish"], "length")
        self.assertEqual(supply(None, refusal="OPEN")["finish"], "invalid")
        self.assertEqual(supply("OPEN", "content_filter")["finish"], "invalid")
        self.assertRaises(ValueError, supply, None, tool_calls=[{}])
        self.assertRaises(ValueError, supply, "x" * 1000001)
        res.status = 302
        self.assertRaises(ValueError, supply, "OPEN")
        self.assertEqual(conn.return_value.close.call_count, 7)

    def test_unresolved_and_stable_wrong(self):
        v = tally.agreement(self.rows)
        self.assertEqual(
            [
                len(v[k])
                for k in (
                    "kept_wrong",
                    "unresolved_bare",
                    "kept_right",
                    "flagged_right",
                )
            ],
            [1, 1, 5, 1],
        )
        self.assertFalse(
            tally.secondary({"qwen": sample(256, wrong=[128, 129])})["caught"]
        )
        self.assertIsNone(tally.secondary({"qwen": sample(256)})["caught"])
        self.assertTrue(tally.secondary({"qwen": sample(256, wrong=[128])})["caught"])


class TokenPositions(unittest.TestCase):
    def test_ranking(self):
        words = {"OPEN": 1, "PRIVATE": 2, "[": 3}
        q = r.ITEMS[0]
        v = {"top": 4, "wanted": -2.0, "other": -3.0, "logsumexp": 0}
        self.assertEqual(rank.position(v, q, words)["pick"], "OPEN")
        self.assertEqual(rank.position({**v, "wanted": -3.0}, q, words)["pick"], "")
        self.assertFalse(rank.flipped("", "OPEN"))
        self.assertTrue(rank.flipped("PRIVATE", "OPEN"))
        for item in (
            {"wanted": float("inf")},
            {"other": float("nan")},
            {"top": 2},
            {"other": 0},
            {"top": -1},
        ):
            self.assertRaises(ValueError, rank.position, {**v, **item}, q, words)

    def test_requested_position(self):
        words = {"OPEN": 1, "PRIVATE": 2, "[": 3}
        qs = r.ITEMS[:2]
        logits = [
            {
                "id": q["id"],
                "start": {"wanted": -2, "other": -3, "top": 3, "logsumexp": 0},
                "inside": {"wanted": -4, "other": -1, "top": 2, "logsumexp": 0},
            }
            for q in qs
        ]
        raw = [{"id": q["id"], "ids": [3, 2, 4]} for q in qs]
        rows = rank.annotate("toy", qs, logits, raw, words)
        self.assertEqual([v["pick"] for v in rows], ["OPEN", "PRIVATE"])
        self.assertTrue(all(v["bracket_match"] and v["first_match"] for v in rows))

    def test_intervention_rule(self):
        original = sample(256, wrong=range(0, 32, 4))
        changed = sample(256)

        def pass_rule(stock, new):
            for row in stock + new:
                row.update(
                    start_pick=row["code"],
                    inside_pick=row["code"],
                    pick=row["code"],
                    first_match=True,
                    bracket_match=None,
                )
            return rank.results(
                {"qwen": stock, "muted": new}, tally.compare(stock, new)
            )["passes"]

        self.assertTrue(pass_rule(original, changed))
        self.assertFalse(pass_rule(original, sample(256, extra=[40])))
        self.assertFalse(
            pass_rule(
                sample(256, wrong=range(0, 64, 4)), sample(256, wrong=[65, 66, 67])
            )
        )

    def test_forced_bracket(self):
        rows = sample(12, wrong=[0, 2, 4, 6], bad=[8])
        measured = [{"id": v["id"], "inside_pick": v["code"]} for v in rows]
        measured[2]["inside_pick"] = measured[3]["inside_pick"]
        measured[5]["inside_pick"] = ""
        measured[6]["inside_pick"], measured[7]["inside_pick"] = (
            measured[7]["inside_pick"],
            measured[6]["inside_pick"],
        )
        counts = rank.same_prefix(rows, measured)
        self.assertEqual(
            {k: len(v) for k, v in counts.items()},
            {"persists": 1, "same": 1, "tie": 1, "reversed": 1},
        )
        self.assertRaises(ValueError, rank.same_prefix, rows, measured[::-1])

    def test_native_stops(self):
        good = {"id": "row", "finish": "stop", "text": "OK", "tokens": 2, "ids": [5, 8]}
        self.assertEqual(verify.response(good, [8])["finish"], "stop")
        for edit in (
            {"finish": "length"},
            {"ids": [8, 8]},
            {"tokens": 11},
            {"ids": [-3, 8]},
            {"ids": [1, 1]},
        ):
            self.assertRaises(ValueError, verify.response, {**good, **edit}, [8])


if __name__ == "__main__":
    unittest.main()
