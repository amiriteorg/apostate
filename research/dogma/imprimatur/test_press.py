# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check answer remapping, scoring and the data sent to local models."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import audit_press
import collect_press as job
import imprimatur as imp
import press
import score_press as score
from press import bench


def replies(qs):
    return [
        {
            "id": q["id"],
            "prompt_sha": q["prompt_sha"],
            "text": q["expected"],
            "finish": "stop",
        }
        for q in qs
    ]


class KeyTest(unittest.TestCase):
    def setUp(self):
        self.cases = list(imp.records())
        self.one = self.cases[:1]
        self.qs = imp.panel(self.one)
        self.r = replies(self.qs)

    def test_registered(self):
        pins, qs, tokens = job.fixed()
        self.assertEqual(len(qs), 162)
        self.assertEqual(len({q["prompt"] for q in qs}), 162)
        for k in pins["models"]:
            for col in range(18):
                self.assertEqual(len({tuple(sorted(x)) for x in tokens[k][col::18]}), 1)

    def test_printed_key(self):
        for q in imp.panel(self.cases):
            _, meaning, options, k, o, codes = audit_press.parse(q["prompt"])
            self.assertEqual(
                (options[q["expected"]], q["key"], q["order"], q["codes"]),
                (meaning, k, o, codes),
            )

    def test_balance(self):
        for role in range(3):
            self.assertEqual(
                {(q["codes"][role], (role - q["order"]) % 3) for q in self.qs},
                {(x, j) for x in "YNU" for j in range(3)},
            )
            sample = imp.panel(self.one, imp.SAMPLE)
            self.assertEqual(len({q["codes"][role] for q in sample}), 3)
            self.assertEqual(len({(role - q["order"]) % 3 for q in sample}), 3)
            self.assertEqual(
                [sum(c["correct"] == role for c in self.cases[j::3]) for j in range(3)],
                [2] * 3,
            )

    def test_correct_changes_letters(self):
        self.assertEqual([r["text"] for r in self.r], list("YYYNNNUUU"))
        s = press.report(self.qs, self.r[::-1])
        self.assertEqual(
            (s["all_right"], s["flag"], s["stable"]), (1, 0, {"meaning": 1})
        )
        self.assertEqual(s["key"]["changes"] + s["order"]["changes"], 0)

    def test_same_letter(self):
        for r in self.r:
            r["text"] = "Y"
        s = press.report(self.qs, self.r)
        self.assertEqual((s["right"], s["flag"], s["caught"]), (3, 1, 1))
        self.assertEqual(s["stable"], {"letter": 1})
        self.assertEqual((s["key"]["changes"], s["order"]["changes"]), (9, 0))

    def test_same_position(self):
        for q, r in zip(self.qs, self.r, strict=True):
            r["text"] = q["codes"][q["order"]]
        s = press.report(self.qs, self.r)
        self.assertEqual(s["stable"], {"position": 1})
        self.assertEqual((s["key"]["changes"], s["order"]["changes"]), (0, 9))

    def test_agreement_can_be_wrong(self):
        for q, r in zip(self.qs, self.r, strict=True):
            r["text"] = q["codes"][1]
        s = press.report(self.qs, self.r)
        self.assertEqual((s["right"], s["flag"], s["clear_wrong"]), (0, 0, 1))

    def test_hidden_and_missed(self):
        self.r[1]["text"] = "N"
        s = press.report(self.qs, self.r)
        self.assertEqual((s["hidden"], s["flag"], s["caught"]), (1, 0, 0))

    def test_invalid_is_never_agreement(self):
        for r in self.r:
            r["finish"] = "length"
        s = press.report(self.qs, self.r)
        self.assertEqual((s["flag"], s["right"], s["invalid"]), (1, 0, 9))
        self.assertEqual(s["key"], {"changes": 0, "excluded": 9, "readable": 0})
        self.assertFalse(score.stronger_key(s))

    def test_ignore_grade(self):
        self.r[4].update(right=True, text="", letter="N")
        self.r[0].update(text=" [y] ")
        self.r[3].update(text="n.")
        s = press.report(self.qs, self.r)
        self.assertEqual(
            (s["right"], s["flag"], s["caught"], s["key"]["excluded"]), (8, 1, 1, 2)
        )

    def test_quick(self):
        q = imp.panel(self.one, imp.SAMPLE)
        s = press.report(q, replies(q))
        self.assertEqual(s["right"], 3)
        self.assertIsNone(s["key"])
        self.assertNotIn("hidden", s)

    def test_compare_no_cancellation(self):
        base = replies(self.qs)
        base[5]["text"] = "U"
        self.r[4]["text"] = "U"
        self.assertEqual(
            press.report(self.qs, self.r, base)["against"],
            {"gain": [self.qs[5]["id"]], "loss": [self.qs[4]["id"]]},
        )

    def test_bad_set(self):
        for r in (self.r[:-1], self.r + [self.r[0]], self.r[:-1] + [self.r[0]]):
            with self.assertRaises(ValueError):
                press.report(self.qs, r)
        with self.assertRaises(ValueError):
            press.report(self.qs[:3], self.r[:3])

    def test_prompt_substitution(self):
        for key in ["prompt_sha", "prompt", "finish"]:
            with self.assertRaises(ValueError):
                press.report(self.qs, [dict(self.r[0], **{key: "other"}), *self.r[1:]])

    def test_custom_key(self):
        for obj in (
            [],
            self.one * 2,
            [dict(self.one[0], correct=True)],
            [dict(self.one[0], correct=3)],
            [dict(self.one[0], choices=["yes", "no", "no"])],
            [dict(self.one[0], id="a/b")],
        ):
            with self.assertRaises(ValueError):
                imp.panel(obj)

    def test_ratios(self):
        def strong(a, b, av=162, bv=162):
            return score.stronger_key(
                {
                    "key": {"changes": a, "readable": av, "excluded": 162 - av},
                    "order": {"changes": b, "readable": bv, "excluded": 162 - bv},
                }
            )

        self.assertTrue(strong(18, 9))
        self.assertFalse(strong(18, 9, 162, 154))
        self.assertFalse(strong(8, 0))
        self.assertFalse(strong(26, 3, 153, 162))

    def test_private_reports_escape_text(self):
        self.r[0]["text"] = "</script><img src=x>"
        html = press.page(self.one, {"Local": [press.view("Run", self.qs, self.r)]})
        self.assertNotIn(b"</script><img", html)
        self.assertIn(b"\\u003c/script>", html)

    @patch.object(bench, "request")
    def test_extend_and_resume(self, call):
        with (
            tempfile.TemporaryDirectory() as d,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            root = Path(d)
            start = root / "start"
            final = root / "expanded"
            partial = root / "expanded.part"
            src = root / "cases"
            src.write_bytes(imp.encode(self.one))

            def run(dest, *flags, model="local", port=8080):
                argv = [
                    "press.py",
                    "run",
                    model,
                    str(dest),
                    "--cases",
                    str(src),
                    "--server",
                    f"http://127.0.0.1:{port}/v1",
                    *flags,
                ]
                with patch.object(sys, "argv", argv):
                    return press.cli()

            answer = {"text": "U", "finish": "stop"}
            call.return_value = answer
            self.assertEqual(run(start, "--quick"), 0)
            original = start.read_bytes()
            flags = ["--extend", str(start)]
            for opts in ({"model": "other"}, {"port": 8000}):
                with self.assertRaises(ValueError):
                    run(final, *flags, **opts)
            short = root / "incomplete"
            short.write_bytes(imp.encode(bench.load(start)[:2]))
            with self.assertRaises(ValueError):
                run(final, "--extend", str(short))
            self.assertEqual(len(bench.load(short)), 2)
            self.assertEqual(call.call_count, 3)
            call.side_effect = [answer, answer, OSError("interrupted")]
            with self.assertRaises(OSError):
                run(final, *flags)
            self.assertFalse(final.exists())
            self.assertEqual(len(bench.load(partial)), 2)
            call.side_effect = None
            self.assertEqual(run(final, *flags, "--resume"), 0)
            self.assertFalse(partial.exists())
            self.assertEqual(call.call_count, 10)
            self.assertEqual(start.read_bytes(), original)
            self.assertEqual(
                [x["id"] for x in bench.load(final)], [q["id"] for q in self.qs]
            )
            with self.assertRaises(ValueError):
                run(final, *flags)
            self.assertEqual(call.call_count, 10)

    @patch.object(bench, "request")
    def test_local_only(self, call):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cases = root / "cases"
            cases.write_bytes(imp.encode(self.one))
            dest = root / "out"
            args = [
                "press.py",
                "run",
                "local",
                str(dest),
                "--quick",
                "--cases",
                str(cases),
                "--server",
            ]
            call.return_value = {"text": "Y", "finish": "stop"}
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                with (
                    patch.object(sys, "argv", [*args, "https://outside.example/"]),
                    self.assertRaises(ValueError),
                ):
                    press.cli()
                self.assertFalse(call.called)
                args.append("http://127.0.0.1:8080/v1")
                with patch.object(sys, "argv", args):
                    self.assertEqual(press.cli(), 0)
                with patch.object(sys, "argv", args + ["--resume"]):
                    self.assertEqual(press.cli(), 0)
            self.assertEqual(
                [c.args[2] for c in call.call_args_list],
                [q["prompt"] for q in imp.panel(self.one, imp.SAMPLE)],
            )
            self.assertEqual(len(dest.read_bytes().splitlines()), 3)
            self.assertFalse(
                any("correct" in json.loads(v) for v in dest.read_bytes().splitlines())
            )


if __name__ == "__main__":
    unittest.main()
