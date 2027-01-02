# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test checkpoint traces, withholding and the offline comparison."""

import json
import unittest
from copy import deepcopy

import checkpoint_reader
import stability
from lectio import ex, read
from test_stability import probe

import checkpoints as cp


class Comparisons(unittest.TestCase):
    def test_strict_format(self):
        q = {"form": "json", "expected": "55"}
        reply = {"text": '```json\n{"answer": 55}\n```', "finish": "stop"}
        self.assertEqual(checkpoint_reader.grade_label(q, reply), "format")
        self.assertFalse(stability.grade(q, reply))
        self.assertEqual(
            checkpoint_reader.grade_label({**q, "expected": "42"}, reply), "wrong"
        )
        self.assertEqual(
            checkpoint_reader.grade_label(q, {**reply, "finish": "length"}), "cut"
        )

    def test_strict_and_observed_reuse(self):
        on, off = probe("42", "62"), probe("62")
        for p in off["pairs"]:
            p["cached"] = 0
        with self.assertRaisesRegex(ValueError, "reuse"):
            stability.compare_probes(on, off, "42")
        result = cp.compare_probes(on, off)
        self.assertEqual(result["fresh"], "changed")
        self.assertEqual(result["on"]["changes"], 2)
        self.assertEqual(result["off"]["reused"], [0, 0])
        self.assertEqual(result["off"]["changes"], 0)
        self.assertEqual(cp.compare_probes(on, probe("42"))["fresh"], "same")
        off["pairs"][1]["cached"] = 10
        with self.assertRaisesRegex(ValueError, "reuse"):
            cp.compare_probes(on, off)

    def test_mismatch_and_unstable(self):
        a, b = probe("yes"), probe("no")
        for key in ("prompt_sha", "input_sha", "tokens_sha"):
            with self.assertRaisesRegex(ValueError, "Different prompts"):
                cp.compare_probes(a, {**b, key: "9" * 64})
        pair = b["pairs"][2]
        pair["replies"][1]["text"] = "yes"
        pair["changed"] = True
        self.assertEqual(cp.compare_probes(a, b)["fresh"], "inconclusive")
        for pair in b["pairs"]:
            for r in pair["replies"]:
                r.update(text="no", tokens=24, finish="length")
            pair["changed"] = False
        self.assertEqual(cp.compare_probes(a, b)["fresh"], "inconclusive")

    def test_chunks(self):
        header = (
            "load_model: context checkpoints enabled, max = 32, min spacing = 8192\n"
        )
        log = (
            header
            + "\n".join(
                "slot | task 8 | " + line
                for line in (
                    "new prompt, n_ctx_slot = 512, task.n_tokens = 216",
                    "restored context checkpoint (pos_min = 0, pos_max = 211, n_tokens = 212, n_past = 211, size = 8 MiB)",
                    "cached n_tokens = 211, memory_seq_rm [211, end)",
                    "cached n_tokens = 212, memory_seq_rm [212, end)",
                    "prompt eval time = 3 ms /   5 tokens",
                )
            )
            + "\n"
        )
        self.assertEqual(cp.extract_log("irrelevant\n" + log), log)
        self.assertEqual(list(cp.starts(log, 32)), [(216, 211, [1, 4], 212)])
        for bad in (
            log.replace("5 tokens", "6 tokens"),
            log.replace("n_tokens = 212, n_past", "n_tokens = 0, n_past"),
            log.replace("n_past = 211", "n_past = 212"),
            log.replace("= 212, memory", "= 211, memory"),
            log.split("prompt eval")[0],
            log.replace("task 8", "task 9", 1),
        ):
            with self.assertRaises(ValueError):
                list(cp.starts(bad, 32))
        with self.assertRaises(ValueError):
            list(cp.starts(log, 0))

    def test_no_grade_change_and_no_repeat(self):
        def answer(text, n):
            return {
                "text": text,
                "finish": "stop",
                "tokens": 1,
                "cached": n,
                "trace": [{"id": int(text)}],
            }

        q = {
            "form": "plain",
            "expected": "42",
            "ora": [answer("60", 0), answer("62", 12)] * 2,
        }
        self.assertEqual(
            cp.contrast(q, "ora", 0, 1),
            {"change": True, "grade": "miss", "first": [1, 1]},
        )
        for r in (answer("62", 13), answer("42", 12)):
            q["ora"][3] = r
            self.assertEqual(
                cp.contrast(q, "ora", 0, 1), {"change": None, "grade": "unstable"}
            )
        self.assertIsNone(cp.decide([True, None, False]))


class Records(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.scores = cp.verify()
        cls.logs = json.loads(read("checkpoints-checks.json"))
        cls.split = json.loads(read("checkpoints-split.json"))
        cls.records = ex.lines(read("checkpoints.jsonl"))

    def test_complete(self):
        self.assertEqual(len(self.rows), 6)
        self.assertEqual(len(self.records), 144)
        self.assertEqual(sum(len(x["replies"]) for x in self.split.values()), 12)
        for q in self.rows:
            for a in cp.ARMS:
                self.assertEqual([r["cache_prompt"] for r in q[a]], [False, True] * 4)
                for r in q[a]:
                    self.assertEqual(sum(r["chunks"]) + r["cached"], r["input"])
        for arm, count in cp.RUNS.values():
            data = [
                r for r in self.records if r["arm"] == arm and r["checkpoints"] == count
            ]
            self.assertEqual(
                [r["id"] for r in data[::2]],
                [q["id"] for q in self.rows + self.rows[::-1]],
            )

    def test_bad_trace(self):
        first = self.records[0]
        for field, value in (("id", -1), ("text", "different"), ("top", [])):
            changed = deepcopy(first)
            changed["trace"][0][field] = value
            with self.assertRaises(ValueError):
                cp.check_trace(changed)
        for value in (float("nan"), 1.0, float("-inf")):
            changed = deepcopy(first)
            changed["trace"][0]["top"][0]["logp"] = value
            with self.assertRaises(ValueError):
                cp.check_trace(changed)
        changed = deepcopy(first)
        changed["trace"][0]["top"][0]["text"] = "unrelated"
        with self.assertRaises(ValueError):
            cp.check_trace(changed)

    def test_bad_stream(self):
        raw = [
            {
                k: v
                for k, v in r.items()
                if k not in ("arm", "prompt", "expected", "form", "chunks", "restored")
            }
            for r in self.records[:24]
        ]
        log = self.logs["ora-32"]
        for key, value in (
            ("checkpoints", 0),
            ("direction", "reverse"),
            ("weight", "0" * 64),
            ("cache_prompt", True),
            ("cached", 1),
            ("processed", 1),
        ):
            with self.assertRaises(ValueError):
                list(
                    cp.stream(
                        cp.panel(), "ora", 32, log, [{**raw[0], key: value}, *raw[1:]]
                    )
                )
        for bad in (raw[:-1], raw[::-1], raw + raw[:1]):
            with self.assertRaises(ValueError):
                list(cp.stream(cp.panel(), "ora", 32, log, bad))

    def test_split_is_separate(self):
        self.assertEqual(set(self.scores["cases"]), {q["id"] for q in self.rows})
        for key, value in (
            ("tokens_sha", "7" * 64),
            ("cached", 1),
            ("cache_prompt", True),
        ):
            bad = deepcopy(self.split)
            bad["224"]["replies"][0][key] = value
            with self.assertRaises(ValueError):
                cp.split_test(self.rows, bad)
        bad = deepcopy(self.split)
        bad["228"]["limits"] = ["224", "224"]
        with self.assertRaises(ValueError):
            cp.split_test(self.rows, bad)


if __name__ == "__main__":
    unittest.main()
