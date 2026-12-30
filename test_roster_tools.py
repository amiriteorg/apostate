# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check that the two prompt sets stay separate and the reader follows the archive."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import ask_or
import hub_dataset
import partial_or
import roster
import roster_brief
import roster_report as report
import roster_study as study
import study_cli
from test_ask_or import fake
from test_neutral import result


class RosterTools(unittest.TestCase):
    def test_exact(self):
        for c in study.examples():
            for j in range(8):
                r = study.record(c, j)
                a, b = study.key(c, j)
                self.assertEqual(
                    roster.exact(r),
                    {"left": a, "right": b, "answer": partial_or.combine(a, b)},
                )
        with redirect_stdout(StringIO()) as f:
            roster.main(["--exact", str(study.HERE / "sample.jsonl")])
        self.assertEqual(len(f.getvalue().splitlines()), 32)
        r = study.record(study.examples()[0], 0)
        self.assertEqual(
            roster.exact({**r, "left": ["amy", r["left"][1]]})["left"], "NO"
        )
        self.assertEqual(roster.exact({**r, "entries": []})["answer"], "UNKNOWN")

    def test_command(self):
        # The command must send the same prompts used for the corresponding study.
        cases = study.examples()
        for structured in (True, False):
            prompts = []

            def run_local(a, rows, schema, respond, prompts=prompts):
                self.assertIn("-brief/", schema)

                def answer(q):
                    prompts.append(q)
                    return fake(["NO"])(q)

                return respond(rows, answer)

            source = "sample" if structured else "plain"
            with patch("ask_split.run_local", run_local), redirect_stdout(StringIO()):
                ask_or.main(
                    [
                        "MODEL",
                        "--roster" if structured else "--allow-unknown",
                        "--brief",
                        "--records",
                        str(study.HERE / f"{source}.jsonl"),
                        "--out",
                        "output.json",
                    ]
                )
            expected = []
            for i in [0, 5, 10, 15]:
                for j in range(8):
                    for k, v in enumerate(partial_or.SIDES):
                        if not structured or study.key(cases[i], j)[k] != "UNKNOWN":
                            expected.append(
                                study.question(cases[i], j, v) + roster_brief.SUFFIX
                            )
            self.assertEqual(prompts, expected)
        with patch("sys.stderr", StringIO()), self.assertRaises(SystemExit):
            ask_or.main(["MODEL", "--brief", "--test", "--out", "output.json"])

    def test_datasets(self):
        all_ids = set()
        for name, source in (("roster", study), ("roster-brief", roster_brief)):
            raw = (hub_dataset.DESTINATION / (name + ".jsonl")).read_bytes()
            self.assertEqual(raw, hub_dataset.render(name))
            items = [json.loads(line) for line in raw.splitlines()]
            self.assertEqual(len(items), 576)
            self.assertEqual(len({x["case_id"] for x in items}), 24)
            qs = source.questions(study.examples())
            self.assertEqual(
                [x["prompt"] for x in items],
                [q for a in zip(*qs, strict=True) for q in a],
            )
            self.assertEqual(
                [x["expected"] for x in items],
                [x["expected"] for x in report.examples()],
            )
            all_ids.update(x["id"] for x in items)
        self.assertEqual(len(all_ids), 1152)

    def test_saved(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "replies.jsonl"

            def write(items):
                f.write_text(
                    "".join(json.dumps(x) + "\n" for x in items), encoding="utf-8"
                )

            for source, read, other in [
                (report.examples, report.imported, roster.imported),
                (roster.brief_examples, roster.imported, report.imported),
            ]:
                rows = [
                    {"id": x["id"], "reply": x["expected"], "limited": False}
                    for x in source()
                ]
                write(reversed(rows))
                scores = report.summarize(study.examples(), read(f))
                self.assertEqual(len(scores["roster"]["correct"]), 192)
                self.assertIsNone(scores["misses"])
                with self.assertRaises(ValueError):
                    other(f)
                for bad in (
                    rows[1:],
                    rows + [rows[0]],
                    [{**rows[0], "limited": 1}, *rows[1:]],
                ):
                    write(bad)
                    with self.assertRaises(ValueError):
                        read(f)
                rows[0]["reply"] = "</script><b>private</b>"
                write(rows)
                scores, page = roster.private(study.examples(), "imported", read(f))
                self.assertNotIn(rows[0]["reply"], page)
                self.assertIn(r"\u003c/script>", page)
                self.assertEqual(scores["direct"]["invalid"], ["1-1"])

    def test_batch(self):
        qs = study.questions(study.examples())
        for provider in ("openai", "anthropic", "gemini"):
            ids = study_cli.provider_batch(qs, provider, "demo", 12)
            lines = [
                json.dumps(
                    result(provider, k, x["expected"], x["id"] == "roster-01-left-2")
                )
                for k, x in zip(ids, report.examples(), strict=True)
            ]
            rows, _ = study_cli.responses(
                ids, provider, "demo", reversed(lines), 12, None, len(study.ARMS)
            )
            scores = report.summarize(study.examples(), rows)
            self.assertEqual(scores["separate"]["invalid"], ["1-2"])
            self.assertEqual(scores["roster"]["invalid"], [])
            self.assertEqual(len(scores["roster"]["correct"]), 192)

    def test_archive(self):
        from research.roster import verify

        with redirect_stdout(StringIO()):
            result = roster.full_report()
            verify.verify_all(result)
        self.assertEqual(
            result["original"]["passed"], {"separate": False, "roster": False}
        )
        for host in study.HOSTS:
            for brief in (False, True):
                scores = result["brief" if brief else "original"]
                s = (scores if brief else scores["hosts"])[host]
                self.assertEqual(
                    [s["costs"][m]["calls"] for m in report.METHODS], [192, 384, 288]
                )
                for method in report.METHODS:
                    c = s[method]
                    self.assertEqual(
                        sum(
                            len(c[k])
                            for k in (
                                "correct",
                                "invalid",
                                "wrong",
                                "missed",
                                "unsupported",
                            )
                        ),
                        192,
                    )
                    if method != "direct":
                        self.assertEqual(
                            len(c["pair"]) + len(c["masked"]), len(c["correct"])
                        )
                if host != "small":
                    self.assertEqual(len(s["direct"]["invalid"]), 0 if brief else 189)
                    if brief:
                        self.assertEqual(len(s["separate"]["masked"]), 64)
        gpu = verify.load("gpu")
        for method in ("separate", "roster"):
            individual = verify.load(method + "-gpu")
            individual["results"][0]["answer"] = "tampered"
            with self.assertRaises(AssertionError):
                verify.individual(gpu, method, individual)
        for brief in (False, True):
            data = verify.load("brief/gpu") if brief else gpu
            data["answers"][0]["text"] += "!"
            with self.assertRaises(AssertionError):
                verify.recount("gpu", data, brief=brief)
