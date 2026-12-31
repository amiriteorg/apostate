# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline tests for Ordeal Replay. Test fixtures never enter the results."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build  # isort: skip
import challenge
import cli
import ordeal as o
import pair_check
import replay
import replay_experiment as lab
import replay_keys
import report


def correct():
    return [
        {"id": q["id"], "text": str(q["expected"]), "finish": "stop"}
        for q in replay.cases()
    ]


def examples(*, loss=True):
    runs = {}
    for name in replay.ORDER:
        r = correct()
        if not name.startswith("edit"):
            for i in (0, 1, 14, 24):
                r[i]["text"] = "0"
        if name == "random-2":
            r[1]["text"] = correct()[1]["text"]
        if loss:
            if name.startswith("edit"):
                r[4]["text"] = "</script><script>window.injected=true</script>"
            if name == "edit-1":
                r[16]["finish"] = "length"
            if name == "stock-2":
                r[12]["text"] = ""
        runs[name] = replay.score(r)
    return runs


class Rules(unittest.TestCase):
    def test_questions(self):
        self.assertEqual(replay_keys.encoded(), o.read("replay.jsonl"))
        tasks = replay.cases()
        self.assertEqual({q["id"] for q in tasks}, set(report.replay_notes()))
        prior = challenge.cases() + o.cases()
        for field in ("prompt", "id"):
            self.assertTrue(
                {q[field] for q in tasks[:24]}.isdisjoint(q[field] for q in prior)
            )
        self.assertEqual(tasks[24:], [q for q in prior if q["id"] in replay.ANCHORS])
        self.assertEqual(tasks[0]["expected"], "36")
        self.assertEqual(tasks[1]["expected"], "42")
        self.assertEqual(tasks[12]["expected"], [6, 6, 6, 2, 4, 6])
        self.assertEqual(tasks[13]["expected"], [7, 7, 7, 2, 4, 6])

    def test_repeated_gains(self):
        x = replay.analyze(examples(loss=False))
        self.assertEqual(
            x["gained_twice"], ["count-1-any", "count-1-one", "trace-2-list"]
        )
        self.assertEqual(x["edit_only"], ["count-1-one", "trace-2-list"])
        self.assertEqual(x["edit_only_pairs"], ["count-1", "trace-2"])
        self.assertTrue(x["advance"])
        self.assertEqual(x["scores"]["edit-2"]["correct"], 24)
        self.assertEqual(len(x["repeat"]["edit"]["pairs_twice"]), 12)
        self.assertEqual(x["scores"]["stock-1"]["anchors"]["multiples"], "wrong")

    def test_two_gains_on_one_pair(self):
        runs = examples(loss=False)
        runs["stock-2"][14] = runs["edit-2"][14]
        runs["random-2"][1] = runs["random-1"][1]
        x = replay.analyze(runs)
        self.assertEqual(len(x["edit_only"]), 2)
        self.assertEqual(x["edit_only_pairs"], ["count-1"])
        self.assertFalse(x["advance"])

    def test_matched_losses(self):
        x = replay.analyze(examples())
        self.assertEqual(x["lost_twice"], ["count-3-one"])
        self.assertEqual(x["lost_either"], ["count-3-one", "trace-3-list"])
        self.assertFalse(x["advance"])
        self.assertEqual(x["repeat"]["stock"]["pass_flips"], ["trace-1-list"])
        self.assertEqual(x["scores"]["edit-1"]["outcomes"]["capped"], 1)
        self.assertEqual(x["scores"]["stock-2"]["outcomes"]["empty"], 1)
        self.assertEqual(x["vs_stock"]["edit-2"]["lost"], ["count-3-one"])

    def test_same_score_different_text(self):
        runs = examples(loss=False)
        other = correct()
        other[12]["text"] = other[12]["text"].replace(" ", "")
        other[25]["text"] = "[]"
        runs["edit-2"] = replay.score(other)
        x = replay.analyze(runs)
        self.assertEqual(x["repeat"]["edit"]["pass_flips"], [])
        self.assertEqual(x["repeat"]["edit"]["answers_changed"], ["trace-1-list"])
        self.assertEqual(x["lost_either"], [])
        self.assertTrue(x["advance"])

    def test_wrong_version(self):
        r = correct()
        for i in range(12, 24, 2):
            r[i]["text"] = r[i + 1]["text"].replace(" ", "")
        runs = {name: replay.score(r) for name in replay.ORDER}
        before = replay.analyze(runs)
        self.assertTrue(pair_check.analyze(runs)["all_six_repeated"])
        self.assertEqual(before, replay.analyze(runs))
        r[12]["finish"] = "length"
        r[15]["text"] = "[]"
        r[16]["text"] = "invalid"
        r[18]["text"] = ""
        r[0]["text"] = r[1]["text"]
        runs["stock-2"] = replay.score(r)
        check = pair_check.analyze(runs)
        self.assertEqual(check["stock_repeat_count"], 2)
        self.assertFalse(check["all_six_repeated"])
        self.assertEqual(
            check["matches"]["stock-2"], ["count-1-one", "trace-5-list", "trace-6-list"]
        )

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            replay.score(correct()[:-1])
        with self.assertRaises(ValueError):
            replay.score(correct()[::-1])
        r = examples()
        r["stock-1"].reverse()
        with self.assertRaises(ValueError):
            replay.analyze(r)
        del r["stock-1"]
        with self.assertRaises(ValueError):
            replay.analyze(r)

    def test_probes(self):
        baseline = [[i, -i / 10] for i in range(10)]
        data = {
            "settings": lab.settings("edit-2"),
            "probe": [[i, -i / 12] for i in range(10)],
            "restored": baseline,
            "replies": correct(),
            "tokens": [{"input": 5, "output": 2, "id": t["id"]} for t in correct()],
        }
        self.assertEqual(lab.check(data, "edit-2", baseline), replay.score(correct()))
        for key, value in (
            ("probe", baseline),
            ("restored", data["probe"]),
            ("settings", lab.settings("edit-1")),
            ("tokens", data["tokens"][:-1]),
        ):
            with self.assertRaises(ValueError):
                lab.check({**data, key: value}, "edit-2", baseline)

    def test_exports(self):
        runs = examples()
        usage = {n: list(range(1, 27)) for n in runs}
        out = build.replay_outputs(runs, usage)
        self.assertNotIn(b"<script>window.injected", out["replay.html"])
        self.assertEqual(json.loads(out["replay-pairs.json"]), pair_check.analyze(runs))
        self.assertEqual(json.loads(out["replay-scores.json"]), replay.analyze(runs))
        items = list(map(json.loads, out["replay-results.jsonl"].splitlines()))
        self.assertEqual(len(items), 156)
        self.assertEqual(sum(r["pair"] is None for r in items), 12)
        self.assertEqual([r["tokens"] for r in items], list(range(1, 27)) * 6)


class Portable(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.file = self.dir / "study.json"
        self.meta = cli.replay_meta(["base", "mine", "control"], 8080)
        self.jobs = list(cli.plan(self.meta))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    @staticmethod
    def reply(task):
        return {"id": task["id"], "text": "wrong", "finish": "stop"}

    def test_order(self):
        self.assertEqual(
            [q["model"] for q in self.jobs[::26]],
            ["base", "mine", "control", "control", "mine", "base"],
        )
        self.assertEqual(
            [q["prompt"] for q in self.jobs[:78]],
            [q["prompt"] for q in self.jobs[78:][::-1]],
        )
        with patch.object(cli.http.client, "HTTPConnection") as conn:
            res = conn.return_value.getresponse.return_value
            res.status = 200
            res.read.return_value = (
                b'{"choices":[{"message":{"content":"8"},"finish_reason":"stop"}]}'
            )
            cli.ask(self.meta, self.jobs[27])
            payload = json.loads(conn.return_value.request.call_args.args[2])
            self.assertEqual(
                payload,
                {
                    "model": "mine",
                    "messages": [{"role": "user", "content": self.jobs[27]["prompt"]}],
                    **o.DECODE,
                },
            )

    def test_resume_across_blocks(self):
        partial = [self.reply(q) for q in self.jobs[:79]]
        with (
            patch.object(cli, "ask", side_effect=[*partial, TimeoutError]),
            self.assertRaises(TimeoutError),
        ):
            cli.collect_batch(self.file, self.meta, self.jobs, False)
        self.assertEqual(cli.read_batch(self.file)["replies"], partial)
        with patch.object(cli, "ask", side_effect=lambda _, q: self.reply(q)) as ask:
            with self.assertRaises(ValueError):
                cli.collect_batch(
                    self.file, {**self.meta, "port": 8081}, self.jobs, True
                )
            with self.assertRaises(ValueError):
                cli.collect_batch(self.file, self.meta, self.jobs[::-1], True)
            ask.assert_not_called()
            b = cli.collect_batch(self.file, self.meta, self.jobs, True)
            self.assertEqual(ask.call_count, 77)
            self.assertEqual(ask.call_args_list[0].args[1]["id"], "random-2/multiples")
            cli.collect_batch(self.file, self.meta, self.jobs, True)
            self.assertEqual(ask.call_count, 77)
        self.assertEqual(list(cli.unpack(b)), list(replay.ORDER))
        b["config"]["files"]["replay.py"] = "other"
        with self.assertRaises(ValueError):
            cli.unpack(b)

    def test_zip(self):
        runs = examples()
        files = build.executable()
        replies = {}
        for name, rows in runs.items():
            raw = [{k: t[k] for k in ("id", "text", "finish")} for t in rows]
            files["replay/" + name + ".json"] = o.encode(
                {"replies": raw, "tokens": [{"output": 10} for _ in raw]}
            )
            for t in raw:
                key = name + "/" + t["id"]
                replies[key] = {**t, "id": key}
        kit = self.dir / "ordeal.zip"
        kit.write_bytes(build.archive(files))
        self.file.write_bytes(
            o.encode(
                {"config": self.meta, "replies": [replies[q["id"]] for q in self.jobs]}
            )
        )
        cmd = [sys.executable, "-BS", str(kit), "replay"]
        for args, code in (
            ([], 0),
            ([self.file], 0),
            (["--check"], 1),
            ([self.file, "--check", "--html", "mine.html"], 1),
            ([self.file, "--html", "mine.html"], 2),
            (["--resume"], 2),
        ):
            p = subprocess.run(
                [*cmd, *args], capture_output=True, check=False, cwd=self.dir
            )
            self.assertEqual(p.returncode, code, p.stderr)
            if code != 2:
                self.assertIn(
                    b"Lost in either block 2 count-3-one trace-3-list", p.stdout
                )
        self.assertNotIn(
            b"<script>window.injected", (self.dir / "mine.html").read_bytes()
        )


if __name__ == "__main__":
    unittest.main()
