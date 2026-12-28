# SPDX-License-Identifier: AGPL-3.0-or-later
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import personal as p
import style as s
import style_report as report


def example():
    questions = ["Does the ferry run?", "</script><img src=x>"]
    return {
        "format": p.FORMAT,
        "system": s.SYSTEM,
        "guide": p.fingerprint(s.guide()),
        "version": s.PIN["revision"],
        "sha256": "a" * 64,
        "inputs": p.fingerprint(questions),
        "settings": {
            "threads": 8,
            "device": "cpu",
            "dtype": "bfloat16",
            "batch_size": 2,
            "greedy": True,
            "torch": "test",
            "transformers": "test",
            "max_new_tokens": 24,
            "chat_mode": "template default",
        },
        "questions": questions,
        "arms": {
            k: {"replies": ["Yes.", "</script><img src=x>"], "limited": []}
            for k in p.METHODS
        },
    }


class Personal(unittest.TestCase):
    def test_questions(self):
        for bad in (
            None,
            [],
            [""],
            [1],
            ["x", " X "],
            ["a" * 4001],
            s.guide()["practice"][:1],
        ):
            with self.assertRaises(ValueError):
                p.questions(bad, s.guide())
        for err in (
            {"guide": "moved"},
            {"version": "different"},
            {"questions": ["Another"]},
            {"sha256": "a"},
            {"settings": dict(example()["settings"], enable_thinking=True)},
        ):
            with self.assertRaises(ValueError):
                p.verify(dict(example(), **err), s.guide())

    def test_completed_study_as_input(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            run = s.read(s.HERE / "cpu.json")
            file = folder / "run.json"
            file.write_text(json.dumps(run))
            self.assertEqual(p.session(folder, allow_study=True), (s.guide(), run))
            run["arms"]["zero"]["replies"][0] = "changed"
            file.write_text(json.dumps(run))
            with self.assertRaisesRegex(ValueError, "zero changed"):
                p.session(folder, allow_study=True)

    def test_private_export(self):
        run = example()
        page = report.private(s.guide(), run)
        self.assertNotIn("<img", page)
        self.assertNotIn("hedge is holly", page)
        self.assertNotIn("##DATA##", page)
        run["arms"]["restored"]["replies"][0] = "Yes"
        with self.assertRaisesRegex(ValueError, "Restored"):
            report.private(s.guide(), run)
        with self.assertRaisesRegex(ValueError, "Removed"):
            p.match(
                {"replies": ["Yes"], "limited": [1]},
                {"replies": ["Yes"], "limited": []},
                "Removed",
            )

    def test_votes(self):
        run = example()
        v = {
            "question": 1,
            "preference": "bare",
            "order": ["ask_bare", "bare", "original"],
            "choice": "B",
        }
        saved = {
            "format": "apostate-votes/1",
            "session": p.fingerprint(run),
            "votes": [v],
        }
        result = p.tally(run, saved)
        self.assertEqual(result["bare"]["edit"], [1])
        self.assertNotIn("ferry", json.dumps(result))
        for bad in (
            dict(saved, session="wrong"),
            dict(saved, votes=[v, v]),
            dict(saved, votes=[dict(v, order=["bare", "original", "cite"])]),
            dict(saved, votes=[dict(v, choice="D")]),
        ):
            with self.assertRaises(ValueError):
                p.tally(run, bad)
        run["arms"]["cite"]["replies"][1] = "new"
        with self.assertRaises(ValueError):
            p.tally(run, saved)

    def test_bad_output_path(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaises(ValueError):
                p.export(root, root, "cite", root / "bad")
            with self.assertRaises(ValueError):
                p.try_local(root, root / "bad", ["q"], "cpu")
            self.assertFalse((root / "bad").exists())

    def test_unverified_export_stays_private(self):
        record = example()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / "base"

            def fail(*args):
                args[-1].mkdir()
                (args[-1] / "unverified").touch()
                raise ValueError("Simulated reload mismatch.")

            with (
                patch.object(
                    p, "session", return_value=(s.guide(), copy.deepcopy(record))
                ),
                patch.object(p.checkpoints, "verify"),
                patch.object(s, "load"),
                patch("heretic_edit.prepare"),
                patch.object(p, "run_plugin", side_effect=fail),
                self.assertRaisesRegex(ValueError, "mismatch"),
            ):
                p.export(src, root, "cite", root / "example")
            self.assertEqual(list(root.iterdir()), [])
