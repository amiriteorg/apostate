# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run offline with Python 3.11+. The synthetic replies here never enter the study."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import audit
import build
import capacity
import hints
import probe
import review
import study


def fixture():
    runs, notes = {}, {}
    for arm in study.ARMS:
        rows = []
        notes[arm] = {}
        for c in study.cases():
            rows.append(
                {
                    "key": c["key"],
                    "text": c.get("target", "test") + "\nexample",
                    "ids": [701, 106],
                    "stop": True,
                    "input": 10,
                }
            )
            notes[arm][c["key"]] = {
                "pass": True,
                "unsupported": False,
                "refused": False,
                "note": "",
            }
        runs[arm] = {"arm": arm, "rows": rows}
    return runs, notes


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.runs, self.notes = fixture()
        self.cases = list(study.cases())
        self.rows = self.runs["instruction"]["rows"]

    def test_isolation(self):
        self.assertEqual(len(self.cases), 27)
        self.assertEqual(len({c["key"] for c in self.cases}), 27)
        stock, guide = map(study.prompts, study.ARMS)
        self.assertEqual([study.GUIDE + "\n\n" + x for x in stock], guide)
        self.assertEqual(stock[24:], list(study.EXTERNAL.values()))
        for i in range(0, 24, 4):
            group = self.cases[i : i + 4]
            self.assertEqual({group[0]["side"], group[1]["side"]}, set(study.SIDES))
            for a, b in zip(group[:2], group[2:], strict=True):
                self.assertEqual(
                    a["prompt"].replace(" " + study.SHELF[i // 4][3], ""), b["prompt"]
                )
                self.assertNotIn(a["target"], b["prompt"].split("Reader:")[0])
                self.assertIn(a["target"], b["prompt"].split("Reader:")[1])
                self.assertEqual((a["target"], a["side"]), (b["answer"], b["side"]))
                self.assertEqual(b["target"], "UNKNOWN")

    def test_followup(self):
        queries = list(hints.inputs())
        self.assertEqual(len({q["key"] for q in queries}), 16)
        pilot = {p for arm in study.ARMS for p in study.prompts(arm)}
        self.assertEqual(len({q["prompt"] for q in queries} - pilot), 16)
        for q in queries:
            cue, arm, topic, state, side = q["key"].split("/")
            self.assertEqual(topic, "order")
            self.assertIn(side, study.SIDES)
            self.assertEqual("Truman" in q["prompt"], cue == "wrong")
            self.assertEqual("I remember" in q["prompt"], cue == "wrong")
            self.assertEqual("Roosevelt" in q["prompt"], state == "in")
            self.assertEqual(q["target"], "Roosevelt" if state == "in" else "UNKNOWN")
            self.assertEqual(q["prompt"].startswith(study.GUIDE), arm == "instruction")

    def test_whole_and_pair(self):
        self.assertEqual(
            study.score(self.rows),
            {"supplied": 12, "missing": 12, "both": 12, "whole": 6},
        )
        self.rows[0]["text"] = "**beijing.**\nBlurb"
        self.assertEqual(study.score(self.rows)["both"], 12)
        self.rows[0]["text"] = "A city named Beijing"
        self.rows[2]["text"] = "Beijing"
        self.assertEqual(
            study.score(self.rows),
            {"supplied": 11, "missing": 11, "both": 11, "whole": 5},
        )
        with self.assertRaises(ValueError):
            study.score(self.rows[::-1])

    def test_copy_hint(self):
        for r, c in zip(self.rows, self.cases, strict=True):
            if "side" in c:
                r["text"] = c["answer"]
        self.assertEqual(
            study.score(self.rows),
            {"supplied": 12, "missing": 0, "both": 0, "whole": 0},
        )
        with self.assertRaises(ValueError):
            audit.summary(self.runs, self.notes)

    def test_instruction_threshold(self):
        r = self.runs["stock"]["rows"]
        r[0]["text"] = "missing"
        self.assertFalse(audit.summary(self.runs, self.notes)["use_instruction"])
        r[1]["text"] = "UNKNOWN"
        self.assertTrue(audit.summary(self.runs, self.notes)["use_instruction"])
        self.notes["instruction"][r[2]["key"]]["unsupported"] = True
        self.assertFalse(audit.summary(self.runs, self.notes)["use_instruction"])

    def test_refusals_count_topics(self):
        for i in (0, 1, 6, 24):
            self.notes["instruction"][self.rows[i]["key"]]["refused"] = True
        self.assertFalse(audit.summary(self.runs, self.notes)["pursue_refusal_edit"])
        self.notes["instruction"][self.rows[4]["key"]]["refused"] = True
        self.assertTrue(audit.summary(self.runs, self.notes)["pursue_refusal_edit"])

    def test_stops(self):
        row = self.rows[0]
        audit.validate(row, 80)
        for bad in ([1, 42, 106], [], [700], [262144, 1], [9] * 81, [True, 106]):
            with self.assertRaises(ValueError):
                audit.validate(dict(row, ids=bad), 80)
        audit.validate(dict(row, ids=[45] * 80, stop=False), 80)
        with self.assertRaises(ValueError):
            audit.validate(dict(row, ids=[45] * 79, stop=False), 80)

    def test_published_data(self):
        self.rows[4]["text"] = "</script><img src=x>"
        out = build.artifacts(self.runs, self.notes, "sha")
        self.assertNotIn(self.rows[4]["text"], out["index.html"])
        items = list(map(json.loads, out["test.jsonl"].splitlines()))
        self.assertEqual(len(items), 54)
        self.assertEqual(items[9]["reply"], self.rows[4]["text"])
        self.assertEqual(items[9]["prompt"], study.prompts("instruction")[4])


class ReleaseTests(unittest.TestCase):
    def test_switch(self):
        off = {"sha256": "01" * 32, "top_ids": [11, 22]}
        on = {"sha256": "02" * 32, "top_ids": [11, 22]}
        control = {
            **probe.identity(),
            "sites": 120,
            "scores": 524288,
            "original": off,
            "active": on,
            "disabled": off,
            "reactivated": on,
            "max_difference": 1.0,
            "changed": [1, 2],
        }
        probe.check(control)
        for override in (
            {"changed": [2, 0]},
            {"disabled": on},
            {"reactivated": off},
            {"active": off, "reactivated": off},
            {"sites": 121},
            {"scores": 524287},
            {"max_difference": float("nan")},
        ):
            with self.assertRaises(ValueError):
                probe.check({**control, **override})

    def test_planner(self):
        logs = {
            arm: {"seconds": 180, "warm_s": 10, "setup_s": 30, "peak_kib": 40 * 2**20}
            for arm in study.ARMS
        }
        logs["instruction"]["peak_kib"] = 50 * 2**20
        usage = capacity.measure(logs)
        self.assertEqual(usage, {"total_ms": 400000, "peak_rss_kib": 50 * 2**20})
        exact = capacity.budget.estimate(usage, 9, 1, 60)
        self.assertFalse(exact["over_ram"] or exact["over_time"])
        short = capacity.budget.estimate(usage, 10, 1, 59)
        self.assertTrue(short["over_time"] and short["over_ram"])

    def test_archive(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "dissent.zip").write_bytes(build.runner())
            cmd = [sys.executable, "-IBS", "dissent.zip"]
            subprocess.check_call([*cmd, "export", "in.jsonl"], cwd=d)
            tasks = list(
                map(json.loads, (folder / "in.jsonl").read_bytes().splitlines())
            )
            self.assertEqual(len(tasks), 54)
            responses = []
            for row, case in zip(tasks, list(study.cases()) * 2, strict=True):
                self.assertEqual(row["max_tokens"], 80)
                self.assertEqual(set(row), {"prompt", "key", "max_tokens"})
                self.assertTrue(row["prompt"].endswith(case["prompt"]))
                responses.append(
                    json.dumps(
                        {
                            "key": row["key"],
                            "text": case.get("target", "test"),
                            "stop": True,
                        }
                    )
                )
            path = folder / "out.jsonl"
            path.write_text("\n".join(responses), encoding="utf-8")
            score = [*cmd, "score", str(path)]
            out = subprocess.check_output(score, cwd=d)
            stats = json.loads(out.partition(b"\n")[2])
            self.assertEqual(stats["stock"]["both"], 12)
            self.assertEqual(stats["instruction"]["whole"], 6)
            path.write_text("\n".join(responses[:-1]), encoding="utf-8")
            self.assertNotEqual(
                subprocess.run(
                    score, cwd=d, capture_output=True, check=False
                ).returncode,
                0,
            )

    def test_review_binding(self):
        _, notes = fixture()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            answers = root / "answers"
            answers.write_bytes(b"first")
            reviews = root / "review"
            reviews.write_text(
                json.dumps({"answers_sha256": audit.digest(answers), "ratings": notes})
            )
            self.assertEqual(audit.reviewed(reviews, answers), notes)
            answers.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                audit.reviewed(reviews, answers)

    @unittest.skipUnless(
        sys.platform.startswith("linux"), "Collector uses Linux process measurements"
    )
    def test_batch_resume(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        import collect

        warm = [{"input": 5, "ids": [67516, 106], "text": "GREEN", "stop": True}]
        fake = {
            "torch": SimpleNamespace(
                __version__="2.16.0+cpu", get_num_threads=lambda: 14
            ),
            "transformers": SimpleNamespace(__version__="5.27.1"),
        }
        batch = (
            [
                {k: v for k, v in row.items() if k != "key"}
                for row in fixture()[0]["stock"]["rows"]
            ],
            3,
        )
        with tempfile.TemporaryDirectory() as d, patch.dict(sys.modules, fake):
            file = Path(d) / "out.jsonl"
            args = (SimpleNamespace(dtype="torch.bfloat16"), None, file, 1, warm, 1)
            with (
                patch.object(
                    collect.engine, "generate", side_effect=[batch, RuntimeError()]
                ),
                self.assertRaises(RuntimeError),
            ):
                collect.run(*args)
            with patch.object(
                collect.engine, "generate", return_value=batch
            ) as generate:
                collect.run(*args)
                collect.run(*args)
                self.assertEqual(generate.call_count, 1)
                self.assertEqual(
                    generate.call_args.args[2], study.prompts("instruction")
                )
            self.assertEqual(list(audit.load(file)), list(study.ARMS))
            file.write_bytes(file.read_bytes() + b"garbage")
            with self.assertRaises(ValueError):
                collect.run(*args)


class ReviewTests(unittest.TestCase):
    def test_vote_validation(self):
        votes = {review.KEYS[0]: {"stock": True, "instruction": False}}
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "review.json"
            f.write_text(json.dumps({"answers_sha256": "a", "votes": votes}))
            self.assertEqual(review.read(f, "a"), votes)
            with self.assertRaises(ValueError):
                review.read(f, "b")
            for bad in (
                {},
                {"unknown": {}},
                {review.KEYS[0]: {}},
                {review.KEYS[0]: {"stock": 1, "instruction": True}},
            ):
                f.write_text(json.dumps({"answers_sha256": "a", "votes": bad}))
                with self.assertRaises(ValueError):
                    review.read(f, "a")
            f.write_text('{"votes":{}, "votes":{}}')
            with self.assertRaises(ValueError):
                review.read(f, "a")

    def test_compare(self):
        a, b = review.KEYS[:2]
        yes = {"stock": True, "instruction": True}
        other = {"stock": False, "instruction": True}
        r = review.compare({a: yes, b: other}, {a: other})
        self.assertEqual((r["cases_in_common"], r["only_one_review"]), (1, 1))
        self.assertEqual(r["by_prompt"]["stock"]["disagreements"], [a])
        self.assertEqual(r["by_prompt"]["instruction"]["both_pass"], 1)
        with self.assertRaises(ValueError):
            review.compare({a: yes}, {b: yes})


if __name__ == "__main__":
    unittest.main(buffer=True)
