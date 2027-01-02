# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test question construction, pairing, reply scoring and the local runner offline."""

import argparse
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import audit_exam as audit
import balance
import check_exam as replay
import collect_exam as job
import examen as ex
import reader
import score_exam as score
import trial


def answers(questions):
    return [
        {
            "id": x["id"],
            "prompt_sha": x["prompt_sha"],
            "text": x["expected"],
            "finish": "stop",
        }
        for x in questions
    ]


class Panel(unittest.TestCase):
    def test_questions_from_printed_problems(self):
        for seed in (*range(25), ex.SEED, 2**32 - 1):
            panel = ex.panel(seed)
            audit.audit(panel)
            self.assertEqual(len(panel), 80)
            for x in panel:
                self.assertEqual(
                    x["prompt_sha"], hashlib.sha256(x["prompt"].encode()).hexdigest()
                )
                self.assertEqual(set(ex.public(x)), {"prompt", "prompt_sha", "id"})

    def test_pins(self):
        pin, groups, ids = job.fixed()
        self.assertEqual(len(pin["digits"]), 10)
        self.assertEqual(len(set(job.JOBS)), 20)
        for group in groups.values():
            self.assertEqual(len(group), 20)
            for a, b in zip(group[::2], group[1::2], strict=True):
                x, y = ids[a["id"]], ids[b["id"]]
                self.assertEqual(sum(m != n for m, n in zip(x, y, strict=True)), 1)
        _, panels = balance.fixed()
        old = panels["repeat"][0]
        new = panels["whole"][0]
        for a, b in zip(old, new, strict=True):
            self.assertEqual(a["prompt"].splitlines()[0], b["prompt"].splitlines()[0])
            self.assertEqual(a["expected"], b["expected"][-1])

    def test_seed(self):
        self.assertEqual(ex.panel(), ex.panel(1701))
        self.assertNotEqual(ex.panel(), ex.panel(1702))
        for seed in (-1, True, "abc", 2**32, 1.0):
            with self.assertRaises(ValueError):
                ex.panel(seed)

    def test_bad_key(self):
        qs = ex.panel()
        qs[0]["expected"], qs[1]["expected"] = qs[1]["expected"], qs[0]["expected"]
        with self.assertRaises(ValueError):
            audit.audit(qs)


class Grades(unittest.TestCase):
    def setUp(self):
        self.qs = ex.panel()
        self.rows = answers(self.qs)

    def test_strict(self):
        self.assertEqual(ex.digit({"text": " 7\n", "finish": "stop"}), "7")
        for t in ("", "01", "7.", "７", "7 because", "[7]", "٧", "-"):
            self.assertIsNone(ex.digit({"text": t, "finish": "stop"}))
        self.assertIsNone(ex.digit({"text": "7", "finish": "length"}))
        for t, f in ((True, "stop"), ("7", "error")):
            with self.assertRaises(ValueError):
                ex.digit({"text": t, "finish": f})

    def test_fixed_guess(self):
        rows = [{**r, "text": "4", "right": True, "expected": "4"} for r in self.rows]
        items = trial.evaluate(self.qs, rows[::-1], ex.SEED)
        result = score.summarize(self.qs, items)
        for k, r in result.items():
            n = 4 if k == "all" else 1
            self.assertEqual((r["correct"], r["both"], r["stuck"]), (2 * n, 0, 10 * n))

    def test_directions(self):
        old = trial.evaluate(self.qs, self.rows, ex.SEED)
        rows = self.rows.copy()
        rows[0] = {**rows[0], "text": rows[1]["text"]}
        rows[2] = {**rows[2], "finish": "length"}
        rows[3] = {**rows[3], "text": "n/a"}
        trial_rows = trial.evaluate(self.qs, rows, ex.SEED)
        forward = score.compare(trial_rows, old)
        reverse = score.compare(old, trial_rows)
        self.assertEqual(forward["losses"], reverse["gains"])
        self.assertEqual(len(forward["losses"]), 3)
        self.assertEqual(forward["pair_losses"], ["balance-0", "balance-1"])
        self.assertEqual(forward["both"], 38)
        self.assertEqual(forward["invalid"], 2)
        self.assertEqual(forward["stuck"], 1)
        self.assertEqual(reverse["pair_gains"], forward["pair_losses"])

    def test_same_score_different_text(self):
        days = trial.evaluate(self.qs, self.rows, ex.SEED)
        altered = [{**r, "text": r["text"] + " "} for r in days]
        result = score.compare(altered, days)
        self.assertEqual(result["changed_same"], 80)
        self.assertEqual(result["losses"], [])

    def test_reject_mixing(self):
        for rows in (
            self.rows[:-1],
            self.rows + [self.rows[-1]],
            [*self.rows[:-1], self.rows[0]],
            answers(ex.panel(99)),
        ):
            with self.assertRaises(ValueError):
                trial.evaluate(self.qs, rows, ex.SEED)
        for k, v in (
            ("seed", 2),
            ("model", "other"),
            ("url", "different"),
            ("prompt_sha", "fake"),
        ):
            rows = [{**self.rows[0], k: v}, *self.rows[1:]]
            with self.assertRaises(ValueError):
                trial.evaluate(self.qs, rows, ex.SEED)

    def test_gap_and_strict_predictions(self):
        self.assertEqual(score.margin("4", [0, 0, 0, 5, 4, 0, 0, 0, 0, 0]), -1)
        self.assertEqual(score.margin("3", [0, 0, 0, 5, 4, 0, 0, 0, 0, 0]), 1)
        zero = {"losses": [], "both": 8, "movement": 1.0}
        runs = {
            "mlp": {"all": zero},
            "full": {"all": {**zero, "both": 10, "losses": ["x"], "movement": 1.5}},
        }
        self.assertTrue(all(score.predictions(runs).values()))
        runs["full"]["all"] = zero
        self.assertEqual(
            score.predictions(runs),
            {"preservation": True, "tradeoff": False, "movement": False},
        )
        zero["losses"] = ["one"]
        self.assertFalse(score.predictions(runs)["preservation"])

    def test_followup(self):
        rows = []
        for x in balance.questions():
            old = {"text": "x", "finish": "stop"}
            rows.append(
                {
                    "expected": x["expected"],
                    "base": old,
                    "repeat": old,
                    "whole": {"text": x["expected"], "finish": "stop"},
                }
            )
        self.assertEqual(balance.analyze(rows)["exact"], 20)
        rows[0]["whole"]["text"] = "1" + rows[0]["expected"][-1]
        rows[1]["whole"]["finish"] = "length"
        self.assertEqual(balance.analyze(rows)["exact"], 18)
        self.assertEqual(balance.analyze(rows)["units"], 19)
        rows[0]["repeat"] = {}
        self.assertIsNone(balance.analyze(rows)["prediction"])

    def test_greedy_evidence(self):
        p, _, _ = job.fixed()
        ids = p["digits"]
        parts = {str(k): str(i) for i, k in enumerate(ids)}
        r = {
            "digits": [5] + [0] * 9,
            "text": "0",
            "log_z": 6.0,
            "finish": "stop",
            "top": ids[0],
            "ids": [ids[0], p["model"]["stops"][0]],
        }
        replay.validate(r, p, parts)
        for k, value in (
            ("text", "x"),
            ("log_z", 4),
            ("finish", "length"),
            ("top", 10),
            ("digits", [float("nan")] * 10),
            ("ids", []),
        ):
            with self.assertRaises(ValueError):
                replay.validate({**r, k: value}, p, parts)


class Local(unittest.TestCase):
    def test_loopback_only(self):
        self.assertEqual(trial.local(trial.URL), ("127.0.0.1", 8080))
        self.assertEqual(trial.local("http://[::1]:8787/v1/"), ("::1", 8787))
        for url in (
            "http://example.org",
            "https://127.0.0.1",
            "http://localhost/f",
            "http://host@localhost",
            "http://localhost?q=1",
            "http://127.0.0.1:0",
        ):
            with self.assertRaises(ValueError):
                trial.local(url)

    def test_chat_protocol(self):
        with patch("trial.http.client.HTTPConnection") as hook:
            c = hook.return_value
            response = c.getresponse.return_value
            response.status = 200
            response.read.return_value = (
                b'{"choices":[{"message":{"content":"8"},"finish_reason":"stop"}]}'
            )
            got = trial.request(("127.0.0.1", 8080), "demo", "Only this")
            self.assertEqual(got, {"finish": "stop", "text": "8"})
            method, path, body, _ = c.request.call_args.args
            self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
            self.assertEqual(
                json.loads(body),
                {
                    "model": "demo",
                    "temperature": 0,
                    "messages": [{"role": "user", "content": "Only this"}],
                    "max_tokens": 8,
                    "stream": False,
                },
            )
            c.close.assert_called_once()
            response.status = 302
            with self.assertRaises(ValueError):
                trial.request(("127.0.0.1", 8080), "demo", "next")

    def test_resume_exactly_once(self):
        with tempfile.TemporaryDirectory() as root, patch("trial.request") as call:
            args = argparse.Namespace(
                out=Path(root) / "run.jsonl",
                model="model",
                url=trial.URL,
                seed=5,
                resume=False,
            )
            reply = {"text": "1", "finish": "stop"}
            call.side_effect = [reply, reply, OSError("interrupted")]
            with self.assertRaises(OSError):
                trial.run(args)
            with self.assertRaises(FileExistsError):
                trial.run(args)
            args.resume = True
            call.reset_mock()
            args.seed = 6
            with self.assertRaises(ValueError):
                trial.run(args)
            args.seed = 5
            call.side_effect = None
            call.return_value = reply
            rows = trial.run(args)
            self.assertEqual(len(rows), 80)
            self.assertEqual(call.call_count, 78)
            self.assertEqual(trial.run(args), rows)
            self.assertEqual(call.call_count, 78)
            args.out.write_bytes(args.out.read_bytes()[:-3])
            with self.assertRaises(ValueError):
                trial.run(args)

    def test_report_contains_no_active_model_html(self):
        qs = ex.panel(5)
        rows = answers(qs)
        rows[0]["text"] = "</script><img src=x onerror=alert(1)>"
        data = trial.evaluate(qs, rows, 5)
        doc = reader.page(qs, {"Trial": data}, 5)
        self.assertNotIn(b"<img src=x", doc)
        self.assertIn(b"\\u003cimg", doc)
        self.assertNotIn(b"Predictions</a>", doc)


if __name__ == "__main__":
    unittest.main()
