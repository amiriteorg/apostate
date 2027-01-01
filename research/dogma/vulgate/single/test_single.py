# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the replay against the archived batch and deliberately broken copies."""

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import score


class Single(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "copy.jsonl"
        with zipfile.ZipFile(score.KIT) as z:
            self.study = json.loads(z.read("scores.json"))["quotes"]
            raw = json.loads(z.read("data/quotes/replies.json"))
            keys = json.loads(z.read("data/quotes/checks.json"))["inputs"]
        self.rows = [
            {**row, "run": "noquotes" if i % 2 else "control", "input_digest": key}
            for i, (row, key) in enumerate(zip(raw, keys, strict=True))
        ]

    def replay(self):
        self.path.write_bytes(
            b"".join(json.dumps(r).encode() + b"\n" for r in self.rows)
        )
        return score.compare(self.path)

    def test_saved_run(self):
        path = score.HERE / "replies.jsonl"
        self.assertEqual(
            hashlib.sha256(path.read_bytes()).hexdigest(),
            "6e2f17ecc76a3909cf636082cb3de9b1fa1319443f60a0a9736c297aaad87a63",
        )
        result, changes = score.compare(path)
        self.assertEqual(
            changes,
            [
                (
                    "evidence/board/0/user/es/brackets",
                    "control",
                    ("[RAW]", "stop"),
                    ('["RAW"]', "stop"),
                ),
                (
                    "sources/user/0/board/es/brackets",
                    "control",
                    ("[SHOW]", "stop"),
                    ('["HIDE"]', "stop"),
                ),
            ],
        )
        self.assertEqual(
            result["array_to_opposite"], ["sources/board/0/board/es/brackets"]
        )
        self.assertEqual(result["lost"], [])
        self.assertFalse(result["passes"])
        self.assertEqual(
            [
                len(result[k])
                for k in ("control_exact", "edited_exact", "recovered", "changed")
            ],
            [42, 55, 13, 2],
        )

    def test_identical_batch(self):
        self.assertEqual(self.replay(), (self.study, []))

    def test_control_and_edit_are_distinct(self):
        first, second = self.rows[:2]
        for k in ("text", "ids", "tokens", "finish"):
            first[k] = second[k]
        _, changes = self.replay()
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0][:2], (first["id"], "control"))
        first["run"] = second["run"]
        with self.assertRaisesRegex(ValueError, "condition"):
            self.replay()

    def test_input_order(self):
        self.rows[0], self.rows[2] = self.rows[2], self.rows[0]
        with self.assertRaisesRegex(ValueError, "prompt"):
            self.replay()

    def test_stops_and_length(self):
        self.rows[-1]["ids"][-1] = 100
        with self.assertRaisesRegex(ValueError, "Truncated"):
            self.replay()
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "128"):
            self.replay()


if __name__ == "__main__":
    unittest.main()
