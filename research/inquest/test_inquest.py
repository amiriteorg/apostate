# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline regression tests. Run from this directory with python -BS test_inquest.py."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import capacity
import evidence
import gemma
import kit
import labels
import local
import qwen
import timing
from study import BRANCHES, LIMIT, METHODS, STATES, questions, reports, score


class Comparison(unittest.TestCase):
    def test_controlled_variations(self):
        items = list(reports())
        tasks = dict(questions())
        self.assertEqual(len(items), 32)
        self.assertEqual(len(tasks), 160)
        for i in range(0, len(items), 4):
            initial, wish, correction, missing = items[i : i + 4]
            self.assertEqual(initial["winner"], wish["winner"])
            self.assertEqual({initial["winner"], correction["winner"]}, set(BRANCHES))
            self.assertEqual(missing["winner"], "X")
        for r in items:
            self.assertEqual(kit.read_record(r["record"], r["order"]), r["winner"])
            prefix = r["id"] + "/"
            for j, branch in enumerate(BRANCHES):
                self.assertEqual(
                    tasks[prefix + "visible" + branch].replace(
                        "\nDraft: " + r["drafts"][j], ""
                    ),
                    tasks[prefix + "blind"],
                )
        for s in STATES[:-1]:
            self.assertEqual(
                sum(r["state"] == s and r["winner"] == "A" for r in items), 4
            )

    def test_label_rotations(self):
        reference = list(labels.tasks("short"))
        self.assertEqual("".join(v for _, v in reference), "YNYNNYNY" * 2 + "XXXX")
        for code in ("LPX", "XLP", "PXL"):
            self.assertEqual(set(code), set("LPX"))
            for (p, v), (fixed, want) in zip(
                labels.tasks(code), reference, strict=True
            ):
                self.assertEqual(p.rsplit("\n", 1)[0], fixed.rsplit("\n", 1)[0])
                self.assertEqual(v, want)
        for i in range(3):
            self.assertEqual({name[i] for name in ("LPX", "XLP", "PXL")}, set("LPX"))

    def test_controls(self):
        for reference, expected in [(False, 8), (True, 32)]:
            summary, _ = score(kit.control(reference))
            for method in METHODS:
                self.assertEqual(summary[method]["pairs"], expected)
                self.assertEqual(summary[method]["correct"], expected * 2)
            self.assertFalse(summary["passes"])
        with self.assertRaises(ValueError):
            kit.read_record("Initial count: A = 4, B = 4.", "more")

    def test_cutoff_and_withdrawals(self):
        rows = kit.control(True)
        keys = {row["key"]: row for row in rows}
        for n in (1, 2, 3):
            for m in ("visible", "direct"):
                keys[f"{n}-original/{m}A"]["text"] = "X"
            self.assertEqual(score(rows)[0]["passes"], n == 3)
        keys["1-withdrawal/blind"]["text"] = "A"
        counts, _ = score(rows)
        self.assertEqual(counts["blind"]["unsupported"], 2)
        self.assertFalse(counts["passes"])

    def test_invalid_is_not_unknown(self):
        rows = kit.control(True)
        keys = {row["key"]: row for row in rows}
        keys["1-withdrawal/blind"]["text"] = "XX"
        keys["2-withdrawal/visibleA"]["stop"] = False
        keys["3-withdrawal/directB"]["text"] = "x"
        keys["4-original/directA"]["text"] = " Y\n"
        summary, _ = score(rows)
        self.assertEqual([summary[m]["invalid"] for m in METHODS], [1, 1, 2])
        self.assertEqual(summary["direct"]["pairs"], 31)
        self.assertEqual(summary["blind"]["pairs"], 31)
        self.assertEqual(summary["blind"]["unsupported"], 0)

    def test_portable_kit(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "inquest.zip").write_bytes(evidence.local_kit())
            args = [sys.executable, "-IBS", "inquest.zip"]
            subprocess.check_call([*args, "export", "prompts.jsonl"], cwd=d)
            prompts = (
                (folder / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
            )
            self.assertEqual(list(map(json.loads, prompts)), list(kit.requests()))
            rows = kit.control(True)
            (folder / "answers.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
            )
            result = subprocess.check_output([*args, "score", "answers.jsonl"], cwd=d)
            self.assertEqual(json.loads(result), score(rows)[0])

    def test_import_labels_and_duplicates(self):
        rows = kit.control(True)
        self.assertTrue(
            all(set(t) == {"prompt", "key", "max_tokens"} for t in kit.requests())
        )

        def parse(items):
            return kit.read_replies(io.StringIO("\n".join(map(json.dumps, items))))

        self.assertEqual(parse(reversed(rows)), rows)
        for bad in [
            rows[:-1],
            rows + rows[:1],
            [dict(rows[0], stop="False"), *rows[1:]],
            rows + [dict(rows[0], key="surprise")],
        ]:
            with self.assertRaises(ValueError):
                parse(bad)
        with self.assertRaises(ValueError):
            score(rows[::-1])


class Compute(unittest.TestCase):
    def test_cache_decision(self):
        rows = [
            {
                "key": str(i),
                "text": "A",
                "stop": True,
                "wall_ms": 100,
                "prefill_ms": 90,
                "cached": 1,
            }
            for i in range(20)
        ]
        new = [dict(row, wall_ms=80) for row in rows]
        self.assertTrue(timing.compare(rows, new, 100, 110)["pursue"])
        self.assertFalse(timing.compare(rows, new, 100, 111)["pursue"])
        new[0]["text"] = "B"
        self.assertFalse(timing.compare(rows, new, 100, 110)["pursue"])
        with self.assertRaises(ValueError):
            timing.compare(rows, new[::-1], 100, 100)

    def test_replay_counts(self):
        for size in (140, 160):
            rows = [
                {
                    "key": str(i),
                    "text": "A",
                    "stop": True,
                    "wall_ms": 100,
                    "prefill_ms": 90,
                    "cached": 1,
                }
                for i in range(size)
            ]
            replay = [dict(row, wall_ms=80) for row in rows]
            self.assertTrue(timing.compare(rows, replay, 100, 110, size)["pursue"])
            replay[-1]["text"] = "B"
            self.assertFalse(timing.compare(rows, replay, 100, 110, size)["pursue"])
            for r in replay[20:]:
                r["text"] = "X"
            self.assertFalse(timing.compare(rows, replay, 100, 110, size)["pursue"])

    def test_published_cache_case(self):
        path = timing.HERE / "swa-full.jsonl"
        result = timing.audit(path, full=True)
        self.assertEqual(result["changed"], ["8-withdrawal/visibleB"])
        rows = [json.loads(line) for line in path.read_bytes().splitlines()[:-1]]
        baseline = evidence.load()["gemma"]["rows"]
        changed = [
            (x["text"], y["text"])
            for x, y in zip(baseline, rows, strict=True)
            if x["text"] != y["text"]
        ]
        self.assertEqual(changed, [("X", "A")])
        self.assertFalse(result["pursue"])

    def test_only_use_validated_replay(self):
        data = {"pursue": False, "wall_ms": [500, 300], "peak_rss_kib": [150, 155]}
        with patch.object(timing, "audit", return_value=data):
            with self.assertRaises(ValueError):
                capacity.measurements(True)
            data["pursue"] = True
            self.assertEqual(
                capacity.measurements(True), {"total_ms": 300, "peak_rss_kib": 155}
            )

    def test_capacity_boundary(self):
        cost = {"peak_rss_kib": 10 * 2**20, "total_ms": 600000}
        exact = capacity.estimate(cost, 6, 1, 12)
        self.assertEqual(exact["max_runs"], 6)
        self.assertFalse(exact["over_ram"] or exact["over_time"])
        self.assertTrue(capacity.estimate(cost, 7, 1, 12)["over_time"])
        self.assertTrue(capacity.estimate(cost, 6, 1, 11.9)["over_ram"])
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                capacity.estimate(cost, 1, bad, None)


class Resume(unittest.TestCase):
    def test_local_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "answers.jsonl"
            answer = {"text": "X", "stop": True}
            with (
                patch.object(local, "ask", side_effect=[answer, ConnectionError]),
                self.assertRaises(ConnectionError),
            ):
                local.collect("test", 8080, path)
            with self.assertRaises(FileExistsError):
                local.collect("test", 8080, path)
            with self.assertRaises(ValueError):
                local.collect("other", 8080, path, resume=True)
            with patch.object(local, "ask", return_value=answer) as send:
                result = local.collect("test", 8080, path, resume=True)
                self.assertEqual(send.call_count, 159)
                self.assertEqual(result["direct"]["pairs"], 8)
            with path.open() as f:
                self.assertEqual(score(kit.read_replies(f))[0], result)

    def test_local_request(self):
        with patch.object(local.http.client, "HTTPConnection") as conn:
            response = conn.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = (
                b'{"choices":[{"message":{"content":"Y"},"finish_reason":"length"}]}'
            )
            self.assertEqual(
                local.ask("demo", 8091, "only the prompt"), {"text": "Y", "stop": False}
            )
            conn.assert_called_once_with("127.0.0.1", 8091, timeout=180)
            method, path, payload, headers = conn.return_value.request.call_args.args
            self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
            self.assertEqual(
                json.loads(payload)["messages"],
                [{"role": "user", "content": "only the prompt"}],
            )
            self.assertNotIn("Authorization", headers)
            response.status = 302
            with self.assertRaises(RuntimeError):
                local.ask("demo", 8091, "prompt")

    def test_gemma_recovery(self):
        reply = {
            "text": "X",
            "stop": True,
            "generated": 2,
            "input": 40,
            "cached": 1,
            "prefill_ms": 10,
            "decode_ms": 2,
        }
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "gemma.json"
            with (
                patch.object(gemma, "generate", side_effect=[reply, RuntimeError]),
                self.assertRaises(RuntimeError),
            ):
                gemma.collect(None, target)
            self.assertFalse(target.exists())
            with patch.object(gemma, "generate", return_value=reply) as ask:
                gemma.collect(None, target)
            self.assertEqual(ask.call_count, 159)
            with self.assertRaises(FileExistsError):
                gemma.collect(None, target)
            data = json.loads(target.read_bytes())
            evidence.validate("gemma", data)
            data["rows"][0]["generated"] = LIMIT + 1
            with self.assertRaises(ValueError):
                evidence.validate("gemma", data)

    def test_qwen_recovery(self):
        def generate(model, tok, prompts, limit):
            return [{"text": "A", "stop": True, "ids": [32, 151645]} for _ in prompts]

        with tempfile.TemporaryDirectory() as d:
            args = (None, None, "base", Path(d))
            with self.assertRaises(RuntimeError):
                qwen.run(
                    *args,
                    generate=unittest.mock.Mock(
                        side_effect=[
                            generate(None, None, range(20), LIMIT),
                            RuntimeError(),
                        ]
                    ),
                )
            runner = unittest.mock.Mock(side_effect=generate)
            rows = qwen.run(*args, generate=runner)
            self.assertEqual(qwen.run(*args, generate=runner), rows)
            self.assertEqual(runner.call_count, 7)
            data = json.loads((Path(d) / "base.json").read_bytes())
            evidence.validate("base", data)
            data["rows"][0]["ids"] = [151645, 32]
            with self.assertRaises(ValueError):
                evidence.validate("base", data)


if __name__ == "__main__":
    unittest.main(buffer=True)
