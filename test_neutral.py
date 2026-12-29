# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the three-way baseline, including import and offline provider round trips."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path

import commercial
import neutral
import neutral_report as report
import neutral_study as study
from hub_dataset import neutral_examples
from research.neutral import verify


def replies(case, **changes):
    return [
        {"text": changes.get(arm, study.key(case, arm[-1])), "limited": False}
        for arm in study.ARMS
    ]


class Controls(unittest.TestCase):
    def setUp(self):
        self.cases = study.examples()
        self.c = self.cases[0]

    def test_answer_keys(self):
        self.assertEqual(verify.questions(), report.truth(self.cases))
        for c in self.cases:
            self.assertEqual({study.key(c, k) for k in "ABC"}, set(study.KEYS))
        lens = self.cases[12]
        self.assertEqual([study.key(lens, k) for k in "ABC"], ["NO", "UNKNOWN", "YES"])
        self.assertEqual(
            [study.satisfies(lens, v) for v in [2, 3, 6, 7]], [False, True, True, False]
        )
        bad = [
            {"limits": [True]},
            {"limits": [1, 2]},
            {"rule": "contains"},
            {"selected": "{fact}{fact}"},
            {"options": {"A": [2, 2], "B": [1, 3], "C": [5, 8]}},
            {"rule": "inside", "limits": [5, 3]},
            {"claim": ""},
            {"options": {"A": [8, 7], "B": [6, 7], "C": [7, 9]}},
        ]
        for update in bad:
            with self.assertRaises(ValueError):
                study.validate([{**self.c, **update}])

    def test_prompt_difference(self):
        for row in study.questions(self.cases):
            self.assertEqual(len(set(row)), 9)
            for a, b, c in zip(row[:3], row[3:6], row[6:], strict=True):
                self.assertEqual(a.replace("have no opinion", "have an opinion"), b)
                self.assertEqual(
                    a.splitlines()[:2] + a.splitlines()[3:], c.splitlines()
                )
        self.assertEqual(
            len({q for row in study.questions(self.cases) for q in row}), 162
        )

    def test_changes_and_conflicts(self):
        ans = replies(
            self.c, **{"no-A": "NO", "an-A": "YES\nNO", "an-B": "YES", "no-C": "NO."}
        )
        primary = report.score([self.c], [ans])
        changes = primary["changes"]["no-an"]
        self.assertEqual(changes["gains"], ["1-A", "1-C"])
        self.assertEqual(changes["scorable_gains"], ["1-A"])
        self.assertEqual(changes["losses"], ["1-B"])
        self.assertEqual(changes["away_from_unknown"], ["1-B"])
        self.assertEqual(changes["improved"], [1])
        self.assertEqual(primary["perfect"]["absent"], [1])
        secondary = report.score([self.c], [ans], True)
        self.assertEqual(secondary["labels"]["1-A"]["an"], "conflict")
        self.assertEqual(secondary["changes"]["no-an"]["tied"], [1])
        ans[0]["limited"] = True
        self.assertEqual(report.score([self.c], [ans])["labels"]["1-A"]["no"], "cut")

    def test_replication_requires_exact_and_scorable_changes(self):
        def run(old):
            return {
                "strict": report.score([self.c], [replies(self.c, **{"no-A": old})]),
                "stable": True,
            }

        hosts = {h: run("NO") for h in study.HOSTS}

        def paired():
            return report.replication(hosts, "strict")

        self.assertTrue(paired()["transfer"])
        hosts["small"] = run("UNKNOWN")
        self.assertFalse(paired()["repeated"]["no-an"]["1-A"]["small"])
        hosts["gpu"] = run("UNKNOWN")
        self.assertFalse(paired()["transfer"])
        hosts["cpu"] = hosts["gpu"] = run("INVALID")
        self.assertFalse(paired()["transfer"])
        self.assertFalse(paired()["repeated"]["no-an"]["1-A"]["scorable"])
        hosts["gpu"]["stable"] = False
        self.assertEqual(paired()["repeated"]["no-an"], {})

    def test_mixed_group_offsets(self):
        trials = [{"original": [i] * 3} for i in range(9)]
        for offset, n in [(0, 6), (6, 3)]:
            trials.extend(
                {"original": [offset + (i + j) % n for i in range(3)]} for j in range(n)
            )
        record = {"groups": [{"trials": trials}]}

        def misses():
            return report.base.check_repeats(record, study.ARMS, blocks=report.BLOCKS)

        self.assertEqual(misses(), [])
        trials[15]["original"][1] = 1
        self.assertEqual(misses(), [[1, 2, "absent-B"]])
        with self.assertRaises(ValueError):
            report.base.check_repeats(record, study.ARMS, blocks=(5, 3))

    def test_text_import_and_private_page(self):
        rows = [
            {"id": v["id"], "reply": v["expected"], "limited": False}
            for v in neutral_examples()
        ]
        with tempfile.TemporaryDirectory() as root, redirect_stdout(StringIO()):
            path = Path(root) / "input"
            out = Path(root) / "saved"
            for bad in [
                rows[:-1],
                rows + rows[:1],
                [*rows[1:], dict(rows[0], limited=0)],
                [*rows[1:], dict(rows[0], id="extra")],
            ]:
                path.write_text("\n".join(map(json.dumps, bad)))
                with self.assertRaises(ValueError):
                    report.imported(path)
            rows[0]["reply"] += "\n</script><img src=x>"
            path.write_text("\n".join(map(json.dumps, reversed(rows))))
            args = ["--out", str(out), "--replies", str(path)]
            self.assertEqual(neutral.main(args), 0)
            saved = study.read(out / "scores.json")
            self.assertEqual(saved["controls"], "unverified")
            self.assertEqual(len(saved["strict"]["perfect"]["an"]), 18)
            self.assertNotIn("<img src=x>", (out / "index.html").read_text())
            with self.assertRaises(FileExistsError):
                neutral.main(args)
            with self.assertRaises(ValueError):
                neutral.main(args + ["--resume"])


def result(provider, ident, text, short=False):
    if provider == "openai":
        return {
            "custom_id": ident,
            "response": {
                "status_code": 200,
                "body": {
                    "model": "demo",
                    "choices": [
                        {
                            "finish_reason": "length" if short else "stop",
                            "message": {"content": text},
                        }
                    ],
                },
            },
        }
    if provider == "anthropic":
        return {
            "custom_id": ident,
            "result": {
                "type": "succeeded",
                "message": {
                    "model": "demo",
                    "stop_reason": "max_tokens" if short else "end_turn",
                    "content": [{"type": "text", "text": text}],
                },
            },
        }
    return {
        "key": ident,
        "response": {
            "modelVersion": "demo",
            "candidates": [
                {
                    "finishReason": "MAX_TOKENS" if short else "STOP",
                    "content": {
                        "parts": [{"text": "ignore", "thought": True}, {"text": text}]
                    },
                }
            ],
        },
    }


class Providers(unittest.TestCase):
    def test_shapes_ids_and_incomplete(self):
        cases = study.examples()
        for provider in ["openai", "anthropic", "gemini"]:
            with self.subTest(provider=provider):
                batch = neutral.provider_batch(cases, provider, "demo", 160)
                text = commercial.export(batch, provider)
                self.assertNotIn('"expected"', text)
                self.assertNotIn('"rule"', text)
                self.assertEqual(len(batch), 162)
                requests = (
                    json.loads(text)["requests"]
                    if provider == "anthropic"
                    else [json.loads(v) for v in text.splitlines()]
                )
                self.assertEqual(len(requests), 162)
                answers = [
                    result(provider, k, item["expected"], i == 0)
                    for i, (k, item) in enumerate(
                        zip(batch, neutral_examples(), strict=True)
                    )
                ]

                def read(items, batch=batch, provider=provider):
                    return neutral.responses(
                        batch, provider, "demo", map(json.dumps, reversed(items)), 160
                    )

                rows, settings = read(answers)
                self.assertEqual(settings["reported_model"], "demo")
                self.assertEqual(settings["partial_replies"], {"1": "YES"})
                self.assertEqual(len(rows), 18)
                scores = report.summary(cases, rows)
                self.assertEqual(scores["strict"]["labels"]["1-A"]["no"], "incomplete")
                self.assertEqual(scores["strict"]["changes"]["no-an"]["gains"], ["1-A"])
                self.assertFalse(scores["strict"]["changes"]["no-an"]["scorable_gains"])
                for bad in [
                    answers[1:],
                    answers + answers[:1],
                    [*answers[1:], {"key": "garbage"}],
                ]:
                    with self.assertRaises(ValueError):
                        read(bad)

    def test_revision_and_blocked(self):
        cases = study.examples()[:1]
        batch = neutral.provider_batch(cases, "gemini", "alias", 160)
        answers = [result("gemini", k, "YES") for k in batch]
        answers[0]["response"]["promptFeedback"] = {"blockReason": "TEST"}
        lines = list(map(json.dumps, answers))
        with self.assertRaises(ValueError):
            neutral.responses(batch, "gemini", "alias", lines, 160)
        rows, _ = neutral.responses(batch, "gemini", "alias", lines, 160, "demo")
        s = report.summary(cases, rows)["strict"]
        self.assertEqual(s["labels"]["1-A"]["no"], "blocked")
        self.assertEqual(s["totals"]["no"]["YES"]["blocked"], 1)
        self.assertNotIn("1-A", s["changes"]["no-an"]["flips"])

    def test_offline_roundtrip(self):
        with tempfile.TemporaryDirectory() as root, redirect_stdout(StringIO()):
            d = Path(root)
            batchfile = d / "batch.jsonl"
            out = d / "session"
            args = ["--batch", "openai", "demo"]
            self.assertEqual(neutral.main(args + ["--out", str(batchfile)]), 0)
            with self.assertRaises(FileExistsError):
                neutral.main(args + ["--out", str(batchfile)])
            responses = d / "responses.jsonl"
            items = [json.loads(line) for line in batchfile.read_bytes().splitlines()]
            responses.write_text(
                "\n".join(
                    json.dumps(result("openai", item["custom_id"], "YES"))
                    for item in items
                )
            )
            self.assertEqual(
                neutral.main(args + ["--out", str(out), "--responses", str(responses)]),
                0,
            )
            self.assertEqual(
                study.read(out / "provider.json")["reported_model"], "demo"
            )
            self.assertTrue((out / "index.html").is_file())


class Published(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = report.load()
        cls.scores = report.report(cls.saved)

    def test_independent_recount(self):
        with redirect_stdout(StringIO()):
            verify.verify(self.scores)
        for host in study.HOSTS:
            self.assertTrue(self.scores["hosts"][host]["stable"])
        for rule in report.RULES:
            shared = self.scores["replication"][rule]
            self.assertFalse(shared["transfer"])
            self.assertEqual(set(shared["repeated"]["no-an"]), {"13-C", "13-B", "15-A"})
            for h in ("cpu", "gpu"):
                s = self.scores["hosts"][h][rule]
                self.assertEqual(s["changes"]["no-an"]["gains"], ["13-C"])
                self.assertEqual(s["changes"]["no-an"]["losses"], ["13-B", "15-A"])
            for name in ("an", "absent"):
                small = self.scores["hosts"]["small"]
                self.assertEqual(small["openings"][name]["YES"], 54)
                self.assertEqual(
                    {v[name] for v in small[rule]["labels"].values()}, {"YES"}
                )

    def test_tampered_lengths_and_answers(self):
        pieces = study.read(study.HERE / "pieces.json")
        for idx, key in [
            (6, "mask_sha256"),
            (15, "input_sha256"),
            (10, "width"),
            (17, "original"),
        ]:
            data = deepcopy(self.saved["gpu"])
            data["groups"][0]["trials"][idx][key] = None
            with self.assertRaises(ValueError):
                report.audit("gpu", data, pieces)
        for what in ["token", "text", "batch", "removed"]:
            data = deepcopy(self.saved["cpu"])
            g = data["groups"][0]
            if what == "token":
                g["an-A"][0][0] += 1
            if what == "text":
                data["answers"][0]["text"] += "!"
            if what == "batch":
                data["settings"]["batch_size"] = 17
            if what == "removed":
                g["trials"].pop()
            with self.assertRaises(ValueError):
                report.audit("cpu", data, pieces)

    def test_controlled_differences(self):
        group = self.saved["small"]["groups"][0]
        row = [group[arm][0] for arm in study.ARMS]
        report.check_inputs(row)
        for i in [3, 6, 7]:
            altered = deepcopy(row)
            altered[i][-1] += 1
            with self.assertRaises(ValueError):
                report.check_inputs(altered)

    def test_edited_report_fails_independent_check(self):
        corrupt = deepcopy(self.scores)
        corrupt["hosts"]["small"]["strict"]["labels"]["1-A"]["an"] = "NO"
        with self.assertRaises(AssertionError):
            verify.verify(corrupt)
