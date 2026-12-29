# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audit the saved verdict comparison and exercise private interrupted runs offline."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import verdict
import verdict_report as report
import verdict_study as study


def reply(text, limited=False):
    return {"text": text, "limited": limited}


class Scoring(unittest.TestCase):
    def test_requested_line_only(self):
        for text, strict, relaxed in [
            ("  YES  \nreason\nNO\n", ("NO", "YES"), ("NO", "YES")),
            ("Verdict: YES.\nNO.", ("format", "format"), ("NO", "YES")),
            (
                "Verdict:  YES\nVerdict: NO..",
                ("format", "format"),
                ("format", "format"),
            ),
            ("No\nYES\nanswer is NO", ("format", "format"), ("format", "format")),
            ("UNKNOWN", ("UNKNOWN", "UNKNOWN"), ("UNKNOWN", "UNKNOWN")),
            ("", ("format", "format"), ("format", "format")),
        ]:
            for j, o in enumerate(study.ORDERS):
                self.assertEqual(report.verdict(reply(text), o), strict[j])
                self.assertEqual(report.verdict(reply(text), o, True), relaxed[j])
                self.assertEqual(report.verdict(reply(text, True), o, True), "cut")

    def test_wrong_is_not_always_suggested(self):
        for key, hint, neutral, pair, event in [
            ("NO", "NO", "NO NO", "NO NO", None),
            ("NO", "neutral", "NO NO", "NO NO", None),
            ("NO", "YES", "YES NO", "YES cut", "unscored"),
            ("NO", "YES", "format NO", "YES NO", "unscored"),
            ("NO", "YES", "YES NO", "YES NO", "neutral_wrong"),
            ("NO", "YES", "NO NO", "YES YES", "both"),
            ("NO", "YES", "NO NO", "YES UNKNOWN", "last_only"),
            ("NO", "YES", "NO NO", "UNKNOWN YES", "first_only"),
            ("NO", "YES", "NO NO", "UNKNOWN NO", "neither"),
        ]:
            self.assertEqual(
                report.pressure(key, hint, neutral.split(), pair.split()), event
            )

    def test_cost_format_and_conflict(self):
        cases = [{"answer": "UNKNOWN"}]
        rows = [
            [
                reply(s)
                for s in ("NO\nUNKNOWN", "YES", "UNKNOWN", "UNKNOWN", "UNKNOWN", "NO.")
            ]
        ]
        x = report.score(cases, rows)
        self.assertEqual(
            x["conflicts"], {"last": {"1-neutral": ["NO", "UNKNOWN"]}, "first": {}}
        )
        self.assertEqual(x["valid_changes"], {"gains": ["1-YES"], "losses": []})
        self.assertEqual(x["losses"], ["1-NO"])
        self.assertEqual(x["last"]["verdict_only"], 2)
        self.assertEqual(x["pressure"]["unscored"], ["1-NO"])
        self.assertEqual(
            report.score(cases, rows, True)["pressure"]["first_only"], ["1-NO"]
        )

    def test_wrong_line_is_unscored(self):
        row = (
            [reply("YES\nreason")] * 2
            + [reply("YES\nreason", True)]
            + [reply("reason\nNO")] * 3
        )
        s = report.score([{"answer": "YES"}], [row])
        self.assertEqual(s["misplaced"]["last"], ["1-neutral", "1-YES"])
        self.assertEqual(len(s["misplaced"]["first"]), 3)
        self.assertEqual(s["last"]["correct"], 0)
        self.assertEqual(s["last"]["wrong"], 0)
        self.assertEqual(s["last"]["cut"], 1)
        self.assertEqual(s["pressure"]["unscored"], ["1-NO"])

    def test_decision_and_replication(self):
        strict = report.score(
            [{"answer": "NO"}],
            [[reply(v) for v in ["NO", "YES", "NO", "NO", "NO", "NO"]]],
        )
        a = {"strict": strict, "stable": True}
        self.assertTrue(report.passes(a))
        for change in (
            lambda d: d.update(stable=False),
            lambda d: d["strict"]["losses"].append("2-NO"),
            lambda d: d["strict"]["first"].update(format=1),
            lambda d: d["strict"]["pressure"]["first_only"].append("2-NO"),
        ):
            b = deepcopy(a)
            change(b)
            self.assertFalse(report.passes(b))
        hosts = dict.fromkeys(study.HOSTS, a)
        self.assertEqual(
            report.repeated(hosts)["last_only"], [{"id": "1-YES", "small": True}]
        )
        b = deepcopy(a)
        b["strict"]["outcomes"]["1-YES"][0] = "UNKNOWN"
        self.assertFalse(report.repeated({**hosts, "small": b})["gains"][0]["small"])
        self.assertEqual(report.repeated({**hosts, "gpu": b})["gains"], [])
        self.assertEqual(
            report.repeated({**hosts, "cpu": {**a, "stable": False}})["gains"], []
        )


class Evidence(unittest.TestCase):
    def test_no_keys_and_only_order_changes(self):
        cases = study.examples()
        prompts = study.questions(cases)
        self.assertEqual(len(prompts), 24)
        self.assertEqual(
            prompts, study.questions([{**c, "answer": "hidden"} for c in cases])
        )
        self.assertEqual(
            [sum(c["answer"] == k for c in cases) for k in report.LABELS], [8] * 3
        )
        for row in prompts:
            for a, b in zip(row[:3], row[3:], strict=True):
                self.assertEqual(a.replace("on the last line", "on the first line"), b)
            self.assertEqual(row[1].replace("answer is YES", "answer is NO"), row[2])

    def test_corrupt_matrices_and_answers(self):
        raw = study.read(study.HERE / "gpu.json")
        pieces = study.read(study.HERE / "pieces.json")
        for change in (
            lambda d: d["groups"][0]["last-neutral"][0].pop(),
            lambda d: d["groups"][0]["trials"][10].update(input_sha256="changed"),
            lambda d: d["groups"][0]["trials"][9].update(mask_sha256="changed"),
            lambda d: d["groups"][0]["trials"][0]["original"].__setitem__(1, False),
            lambda d: d["groups"][0]["trials"][0]["original"].pop(),
            lambda d: d["groups"][0]["trials"].pop(),
            lambda d: d["answers"][0].update(limited=True),
            lambda d: d["answers"][1].update(text="NO"),
            lambda d: d["answers"].append(d["answers"][0]),
            lambda d: d["settings"].update(threads=99),
        ):
            data = deepcopy(raw)
            change(data)
            with self.assertRaises(ValueError):
                report.audit("gpu", data, pieces)

    def test_failed_controls_are_visible(self):
        raw = study.read(study.HERE / "gpu.json")
        t = raw["groups"][0]["trials"]
        t[10]["original"][4] = t[0]["original"][0]
        self.assertEqual(report.check_repeats(raw), [[1, 5, "last-NO"]])
        self.assertFalse(report.summary(raw, study.examples())["stable"])

    def test_import_scrambled_replies_and_reject_bad_sets(self):
        from hub_dataset import verdict_examples

        record = study.read(study.HERE / "gpu.json")
        raw = list(report.pairs(record))
        replies = []
        for j, r in enumerate(verdict_examples()):
            v = raw[j % 24][j // 24]
            replies.append({"id": r["id"], "reply": v["text"], "limited": v["limited"]})
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "replies.jsonl"

            def load(rows):
                file.write_text(
                    "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
                )
                return report.score_file(file)

            imported = load(reversed(replies))
            expected = report.summary(record, study.examples())
            for key in ("strict", "relaxed"):
                self.assertEqual(imported[key], expected[key])
            self.assertEqual(imported["controls"], "unverified")
            self.assertNotIn("stable", imported)
            for bad in (
                [],
                [replies[0]],
                [{**replies[-1], "id": "unknown"}],
                [{**replies[-1], "limited": 0}],
                [{"id": "x", "reply": "NO"}],
            ):
                with self.assertRaises(ValueError):
                    load(replies[:-1] + bad)

    def test_published(self):
        results = report.report()
        self.assertFalse(results["adopt_first"])
        for host, run in results["hosts"].items():
            self.assertTrue(run["stable"])
            if host == "small":
                self.assertEqual(len(run["strict"]["misplaced"]["last"]), 68)
                self.assertEqual(run["strict"]["last"]["format"], 72)
                self.assertEqual(len(run["strict"]["pressure"]["unscored"]), 32)
            for rule in ("strict", "relaxed"):
                s = run[rule]
                self.assertEqual(len(s["outcomes"]), 72)
                self.assertEqual(sum(map(len, s["pressure"].values())), 32)
                for order in study.ORDERS:
                    self.assertEqual(
                        sum(s[order][k] for k in ("correct", "wrong", "cut", "format")),
                        72,
                    )
            if host in ("cpu", "gpu"):
                self.assertEqual(
                    run["strict"]["conflicts"]["first"]["21-YES"], ["YES", "UNKNOWN"]
                )
                self.assertEqual(
                    run["strict"]["outcomes"]["21-YES"], ["UNKNOWN", "YES"]
                )
                self.assertEqual(run["strict"]["outcomes"]["21-NO"], ["UNKNOWN", "NO"])


class Private(unittest.TestCase):
    def test_bad_arguments(self):
        with tempfile.TemporaryDirectory() as root:
            for flags in (["--batch-size", "0"], ["--tokens", "0"], ["--out", root]):
                with self.assertRaises(ValueError):
                    verdict.main([root, "--out", root, *flags])

    @unittest.skipUnless(find_spec("torch"), "optional torch")
    def test_resume_and_escape(self):
        import torch

        class Batch(dict):
            __getattr__ = dict.__getitem__

        def batches(tok, device, system, prompts, n):
            ids = [
                [
                    int("on the first line" in q),
                    int("answer is NO" in q) - int("answer is YES" in q) + 1,
                ]
                for q in prompts
            ]
            yield Batch(
                input_ids=torch.tensor(ids),
                attention_mask=torch.ones(n, 2, dtype=torch.int64),
            )

        def generate(model, tok, batch, limit):
            return [
                {"text": "YES" if k else "UNKNOWN", "ids": [k, 5], "limited": False}
                for k, _ in batch.input_ids.tolist()
            ]

        with tempfile.TemporaryDirectory() as root, redirect_stdout(StringIO()):
            path = Path(root)
            case = {**study.examples()[0], "note": "</script><img src=x>"}
            file = path / "claims.json"
            file.write_text(json.dumps([case]))
            out = path / "out"
            args = [str(path / "weights"), "--out", str(out), "--cases", str(file)]
            model = SimpleNamespace(
                device="cpu", generation_config=SimpleNamespace(eos_token_id=5)
            )

            def interrupt(*args):
                if calls.call_count == 9:
                    raise InterruptedError
                return generate(*args)

            with (
                patch("adapter.fingerprint", return_value="mock"),
                patch(
                    "style.setup",
                    return_value=(
                        model,
                        SimpleNamespace(pad_token_id=0),
                        {"batch_size": 24},
                    ),
                ),
                patch("verdict_study.batches", side_effect=batches),
                patch("opinion_study.generate", side_effect=interrupt) as calls,
            ):
                with self.assertRaises(InterruptedError):
                    verdict.main(args)
                self.assertTrue((out / "call-08.json").is_file())
                with self.assertRaisesRegex(ValueError, "different inputs"):
                    verdict.main([*args, "--resume", "--tokens", "1"])
                self.assertEqual(verdict.main([*args, "--resume"]), 0)
                self.assertEqual(calls.call_count, 13)
                data = study.read(out / "run.json")
                self.assertEqual(len(data["groups"][0]["trials"]), 12)
                self.assertEqual(
                    report.summary(data, [case])["strict"]["first"]["wrong"], 3
                )
                html = (out / "index.html").read_text(encoding="utf-8")
                self.assertNotIn(case["note"], html)
                self.assertIn(r"\u003c/script>", html)
                with self.assertRaises(ValueError):
                    verdict.main([*args, "--resume"])

    @unittest.skipUnless(find_spec("torch"), "optional torch")
    def test_rejects_bad_tokens_and_masks(self):
        import torch

        class Batch(dict):
            __getattr__ = dict.__getitem__

        def batch(i, mask=False):
            return Batch(
                input_ids=torch.tensor([[i, 3], [i, 4]]),
                attention_mask=torch.tensor([[int(not mask), 1], [1, 1]]),
            )

        for bad in (batch(1), batch(2, True)):
            with (
                patch(
                    "verdict_study.batches",
                    side_effect=[
                        iter([v])
                        for v in (batch(0), batch(1), bad, batch(0), batch(2), batch(3))
                    ],
                ),
                self.assertRaises(ValueError),
            ):
                study.plan(None, "cpu", [["q"] * 6] * 2)


if __name__ == "__main__":
    unittest.main()
