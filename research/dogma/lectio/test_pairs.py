# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the registered pairs and the local scorer without running a model."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import bare
import bare_study
import collect_pairs
import pairs_study as study
import run_lectio as cli
from lectio import ex, read
from test_forms import solve

import pairs
import pairs_reader


def answer(q, n=None):
    value = n if n is not None else int(q["expected"])
    payload = value if q["form"] == "plain" else {"answer": value}
    return {"text": json.dumps(payload), "finish": "stop"}


def perfect():
    return [{**q, **{a: answer(q) for a in pairs.ARMS}} for q in pairs.panel()]


def example():
    return [{**cli.identity(q), **answer(q)} for q in pairs.panel()]


def evidence():
    rows = perfect()
    checks = {"build": study.RUNTIME, "weights": pairs.WEIGHTS.copy(), "reverse": {}}
    for arm in pairs.ARMS:
        for q in rows:
            q[arm].update(
                tokens=3, input=202, input_sha=q["prompt_sha"], tokens_sha="c" * 64
            )
        checks["reverse"][arm] = [
            {
                **q[arm],
                "id": q["id"],
                "prompt_sha": q["prompt_sha"],
                "weight": pairs.WEIGHTS[arm],
            }
            for q in pairs.controls(rows)
        ]
    return rows, checks


class Pairs(unittest.TestCase):
    def test_registered_key(self):
        rows = pairs.panel()
        self.assertIn(ex.sha(ex.encode(rows)).encode(), read("PAIRS.md"))
        old = {
            r["prompt"]
            for f in ("forms", "smol-pilot")
            for r in ex.lines(read(f + ".jsonl"))
        }
        self.assertFalse(old & {r["prompt"] for r in rows})
        for r in rows:
            self.assertEqual(str(solve(r["task"], r["prompt"])), r["expected"])
        self.assertEqual(len(pairs.controls(rows)), 16)
        self.assertEqual(
            pairs.controls(rows), (rows[:4] + rows[44:52] + rows[-4:])[::-1]
        )

    def test_prompt_export(self):
        for seed in (109, 110, 901):
            rows = pairs.panel(seed)
            prompts = cli.prompts(seed, suite="pairs")
            self.assertEqual(len(prompts), 96)
            self.assertEqual(len({q["prompt"] for q in prompts}), 96)
            self.assertEqual(len({q["id"] for q in prompts}), 96)
            for q, p in zip(rows, prompts, strict=True):
                self.assertEqual(set(p), {"id", "prompt", "prompt_sha", "limit"})
                self.assertEqual(p["prompt_sha"], ex.sha(q["prompt"].encode()))
                self.assertEqual(p["limit"], 24)
            for offset in range(0, 96, 4):
                a, b, c, d = rows[offset : offset + 4]
                self.assertEqual(a["form"], d["form"])
                self.assertEqual(b["form"], c["form"])
                self.assertEqual(len({x["pair"] for x in (a, b, c, d)}), 1)
                self.assertNotEqual(a["expected"], c["expected"])
                for x, y in ((a, b), (c, d)):
                    self.assertEqual(x["expected"], y["expected"])
                    self.assertNotEqual(x["form"], y["form"])
                    self.assertEqual(
                        x["prompt"].rsplit("\n", 1)[0], y["prompt"].rsplit("\n", 1)[0]
                    )

    def test_one_correct_on_opposite_sides(self):
        rows = perfect()
        a, b, c, d = rows[:4]
        a["ora"] = answer(d)
        c["ora"] = answer(b)
        results = study.measure(rows, pairs.ARMS)["race"]
        self.assertEqual(results["changes"]["ora"]["swapped"], ["race-1"])
        self.assertEqual(len(results["consistent"]["ora"]), 11)
        self.assertNotIn("race-1", results["consistent"]["ora"])
        self.assertEqual(len(results["consistent"]["gsq"]), 12)
        for entry in results["scores"]["ora"].values():
            self.assertEqual(
                (entry["right"], entry["solved"], entry["same"]), (23, 11, 1)
            )

    def test_four_way_filter(self):
        rows = perfect()
        # Even the valid comparison on the second build must drop out here.
        rows[0]["ora"] = {"text": "17", "finish": "length"}
        rows[1]["gsq"] = answer(rows[1], 0)
        rows[2]["gemma"] = {"text": "true", "finish": "stop"}
        rows[3]["ora"] = answer(rows[3], 0)
        v = study.measure(rows, pairs.ARMS)["all"]
        c = v["cross"]
        self.assertEqual(c["eligible"], 47)
        self.assertEqual(c["cases"]["excluded"], ["race-1A"])
        self.assertEqual(c["cases"]["both"], ["race-1B"])
        self.assertEqual((c["format"], c["model"]), (1, 1))
        self.assertEqual(v["scores"]["ora"]["plain"]["valid_pairs"], 23)
        self.assertEqual(v["changes"]["ora"]["excluded"], ["race-1A"])

    def test_all_four_edges(self):
        # A question that only changes with the file, one only with the format.
        rows = perfect()
        for r in rows[:2]:
            r["gsq"] = answer(r, 0)
        for arm in ("ora", "gsq"):
            rows[2][arm] = answer(rows[2], 0)
        # Both endpoints change, but neither end is correct.
        for i, r in enumerate(rows[4:6]):
            r["ora"] = answer(r, -i)
            r["gsq"] = answer(r, -1 + i)
        c = study.measure(rows, pairs.ARMS)["all"]["cross"]
        self.assertEqual(c["cases"]["model"], ["race-1A"])
        self.assertEqual(c["cases"]["format"], ["race-1B"])
        self.assertEqual(c["cases"]["both"], ["race-2A"])
        self.assertEqual(
            c["directions"]["format"], {"fixed": 0, "lost": 2, "both_wrong": 2}
        )
        self.assertEqual(
            c["directions"]["model"], {"fixed": 0, "lost": 2, "both_wrong": 2}
        )

    def test_wrong_shape_cannot_solve(self):
        replies = example()
        q = pairs.panel()[1]
        replies[1]["text"] = q["expected"]
        replies[2]["text"] = '{"answer":0,"answer":1}'
        _, result = cli.evaluate(109, replies[::-1], suite="pairs")
        v = result["race"]["scores"]["trial"]["json"]
        self.assertEqual(
            (v["right"], v["valid"], v["solved"], v["recoverable"]), (22, 22, 11, 1)
        )
        self.assertNotIn("cross", result["all"])

    def test_thresholds(self):
        report = study.measure(perfect(), pairs.ARMS)
        self.assertFalse(any(pairs.predictions(report).values()))
        c = report["all"]["cross"]
        c.update(eligible=40, format=20, model=19)
        for arm in ("ora", "gsq"):
            report["race"]["scores"][arm]["plain"]["right"] = 21
            report["python"]["scores"][arm]["plain"]["solved"] = 11
            report["python"]["scores"][arm]["json"]["solved"] = 11
        j = report["race"]["scores"]["gsq"]["json"]
        j.update(valid_pairs=10, same=6)
        self.assertEqual(
            pairs.predictions(report),
            dict.fromkeys(("format", "races", "repeat", "loops"), True),
        )
        c["eligible"] = 39
        j["valid_pairs"] = 9
        self.assertIsNone(pairs.predictions(report)["format"])
        self.assertIsNone(pairs.predictions(report)["repeat"])

    def test_unmatched_inputs_or_replay(self):
        rows, checks = evidence()
        self.assertIsNotNone(study.report(rows, checks)["predictions"])
        rows[10]["ora"]["tokens_sha"] = "0" * 64
        report = study.report(rows, checks)
        self.assertIsNone(report["predictions"])
        self.assertEqual(report["input_mismatches"], [rows[10]["id"]])
        rows, checks = evidence()
        checks["reverse"]["gemma"][1]["text"] = "2"
        report = study.report(rows, checks)
        self.assertIsNone(report["predictions"])
        self.assertEqual(report["replay_mismatches"], [["gemma", rows[-2]["id"]]])
        self.assertIn(
            b"Verdicts withheld", pairs_reader.page(rows, pairs.ARMS, 109, report)
        )

    def test_record_binding(self):
        rows, checks = evidence()
        for field, value in (
            ("id", "unknown"),
            ("weight", "0" * 64),
            ("prompt_sha", "0" * 64),
            ("input", 513),
            ("tokens", 0),
            ("tokens", True),
            ("finish", "length"),
        ):
            copy = deepcopy(checks)
            copy["reverse"]["ora"][2][field] = value
            with self.assertRaises(ValueError, msg=field):
                study.report(rows, copy)
        with self.assertRaises(ValueError):
            study.report(rows[::-1], checks)

    def test_interrupted_collection(self):
        rows, checks = evidence()
        data = [
            {
                **q["ora"],
                "weight": pairs.WEIGHTS["ora"],
                "id": q["id"],
                "prompt_sha": q["prompt_sha"],
            }
            for q in rows
        ]
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            primary = path / "primary.jsonl"
            replay = path / "reverse.jsonl"
            primary.write_bytes(ex.encode(data[:95]))
            work = collect_pairs.pending("ora", path, True)
            self.assertEqual([(k, len(q) - k) for _, q, k in work], [(95, 1), (0, 16)])
            for arm, resume in (("gsq", True), ("ora", False)):
                with self.assertRaises(ValueError):
                    collect_pairs.pending(arm, path, resume)
            replay.write_bytes(ex.encode(checks["reverse"]["ora"][:3]))
            with self.assertRaises(ValueError):
                collect_pairs.pending("ora", path, True)
            primary.write_bytes(ex.encode(data))
            ((name, qs, n),) = collect_pairs.pending("ora", path, True)
            self.assertEqual((name, len(qs), n), (replay, 16, 3))
            replay.write_bytes(ex.encode(checks["reverse"]["ora"]))
            self.assertEqual(collect_pairs.pending("ora", path, True), [])
            for bad in (
                ex.encode(data)[:-1],
                ex.encode(data[::-1]),
                ex.encode([*data, data[0]]),
            ):
                primary.write_bytes(bad)
                with self.assertRaises(ValueError):
                    collect_pairs.pending("ora", path, True)

    def test_wrong_seed_or_missing_replies(self):
        replies = example()
        for bad in (
            replies[:-1],
            [replies[1], *replies[1:]],
            [{**replies[0], "limit": 25}, *replies[1:]],
        ):
            with self.assertRaises(ValueError):
                cli.evaluate(109, bad, suite="pairs")
        with self.assertRaises(ValueError):
            cli.evaluate(110, replies, suite="pairs")
        with self.assertRaises(ValueError):
            cli.evaluate(109, replies, suite="forms")

    def test_bare_changes_only_instruction(self):
        self.assertIn(ex.sha(ex.encode(bare.questions())).encode(), read("BARE.md"))
        for seed in (109, 110):
            tasks = cli.requests(seed, suite="bare")
            for q, v in zip(pairs.panel(seed), tasks, strict=True):
                self.assertEqual(q["expected"], v["expected"])
                self.assertNotEqual(q["id"], v["id"])
                self.assertEqual(
                    v["prompt"],
                    q["prompt"] + (bare.SUFFIX if q["form"] == "json" else ""),
                )
                self.assertEqual(v["prompt_sha"], ex.sha(v["prompt"].encode()))
        with self.assertRaises(ValueError):
            cli.evaluate(109, example(), suite="bare")

    def test_one_fence_only(self):
        q = bare.questions()[0]
        body = answer(q)["text"]
        fenced = "```json\n" + body + "\n```"

        def decode(text):
            return bare.number(q, {"text": text, "finish": "stop"}, unwrap=True)

        self.assertEqual(decode(fenced), q["expected"])
        self.assertEqual(decode(body), q["expected"])
        self.assertIsNone(bare.number(q, {"text": fenced, "finish": "stop"}))
        self.assertIsNone(
            bare.number(q, {"text": fenced, "finish": "length"}, unwrap=True)
        )
        for text in (
            "Hi " + fenced,
            fenced + fenced,
            "```\n" + fenced + "\n```",
            fenced.replace(body, q["expected"]),
            fenced.replace(body, '{"answer":42,"answer":42}'),
            fenced.replace(body, '{"answer":"42"}'),
        ):
            self.assertIsNone(decode(text))

    def test_follow_up_separates_parse_failures_and_changed_numbers(self):
        follow = bare.questions()
        for q in follow:
            q.update(original=answer(q), gemma=answer(q))
        a, b, c, d = follow[:4]
        a["original"] = answer(a, -1)
        b["gemma"] = answer(b, -1)
        c.update(original=answer(c, -1), gemma=answer(c, -2))
        d["gemma"]["text"] = "no number"
        follow[4]["gemma"]["text"] = '{\n"answer":-1\n}'
        v = bare_study.measure(follow)
        self.assertEqual((v["same"], v["multiline"]), (43, 1))
        self.assertEqual(v["bare"], {"valid": 47, "right": 44, "solved": 21})
        self.assertEqual(
            v["moves"],
            {
                "fixed": ["race-1A"],
                "lost": ["race-1B", "race-3A"],
                "both_wrong": ["race-2A"],
                "excluded": ["race-2B"],
            },
        )
        html = pairs_reader.follow_up({**v, "predictions": bare.predictions(v)})
        for q in follow[:5]:
            self.assertIn(f'<a href="#{q["pair"]}">{q["case"]}</a>', html)

    def test_follow_up_control_and_preservation(self):
        primary, _ = evidence()
        follow = bare.questions()
        for q, src in zip(follow, bare_study.originals(primary), strict=True):
            q.update(
                original=src["gemma"], original_id=src["id"], gemma=src["gemma"].copy()
            )
            q["original"]["text"] = "```json\n" + q["original"]["text"] + "\n```"
        checks = {
            "build": study.RUNTIME,
            "weight": pairs.WEIGHTS["gemma"],
            "reverse": [
                {
                    **q["gemma"],
                    "id": q["id"],
                    "prompt_sha": q["prompt_sha"],
                    "weight": pairs.WEIGHTS["gemma"],
                }
                for q in pairs.controls(follow)
            ],
        }
        self.assertEqual(len(checks["reverse"]), 8)

        def run(baseline=None):
            return bare_study.report(
                follow, checks, primary, {"replay_mismatches": baseline or []}
            )

        v = run()
        self.assertEqual(
            (
                v["original"]["valid"],
                v["unwrapped"]["solved"],
                v["bare"]["solved"],
                v["same"],
            ),
            (0, 24, 24, 48),
        )
        for i in range(5, 14):
            follow[i]["gemma"]["text"] = '{"answer":-1}'
        self.assertEqual(run()["predictions"], {"valid": True, "preserved": False})
        self.assertIsNone(run([["gemma", "failed"]])["predictions"])
        checks["reverse"][1]["text"] = "changed"
        self.assertIsNone(run()["predictions"])
        follow[4]["original_id"] = "wrong"
        with self.assertRaises(ValueError):
            run()

    def test_answer_explanations(self):
        for seed in (109, 110, 901):
            for q in pairs.panel(seed):
                result = pairs_reader.working(q)
                self.assertEqual(result.rstrip(".").split()[-1], q["expected"])
                with self.assertRaises(ValueError):
                    pairs_reader.working({**q, "expected": "-1"})

    def test_personal_report(self):
        replies = example()
        attack = "</script><img src=x>"
        for r in replies:
            r.update(model=attack, url="http://127.0.0.1:7777")
        replies[2]["text"] = attack
        rows, _ = cli.evaluate(109, replies, example(), suite="pairs")
        html = pairs_reader.page(rows, ["reference", "trial"], 109).decode()
        self.assertIn("&lt;img src=x&gt;", html)
        for private in (
            attack,
            "127.0.0.1",
            "Registered plan",
            "reverse-order replays",
            "Gemma",
        ):
            self.assertNotIn(private, html)
        self.assertEqual(html.count('class="case"'), 24)


if __name__ == "__main__":
    unittest.main()
