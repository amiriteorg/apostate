# SPDX-License-Identifier: AGPL-3.0-or-later
import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import dial as d
import dial_reader
from research.dial import verify


def example():
    rows = [["A", "A count of 1</script><img src=x>", "There is one.", "TRUE", "One."]]
    answers = {"replies": ["TRUE", "TRUE", "UNKNOWN"], "limited": []}
    arms = {k: copy.deepcopy(answers) for k in d.ORDER}
    arms["50"]["replies"] = ["TRUE", "FALSE", "true!"]
    return rows, {
        **d.identity("local", rows, "Be concise.", "a" * 64, "b" * 64, {}),
        "copies": {level: level * 32 for level in d.STEPS},
        "arms": arms,
    }


def write(folder, rows, data):
    manifest = {
        "experiment": {k: v for k, v in data.items() if k != "arms"},
        "runner": "test",
    }
    for k, obj in (("run", data), ("manifest", manifest), ("cases", rows)):
        d.publish(folder / (k + ".json"), obj)
    for k, answers in data["arms"].items():
        d.publish(
            folder / (k + ".json"),
            {"answers": answers, "digest": d.fingerprint([manifest, k, answers])},
        )


class Dial(unittest.TestCase):
    def test_questions(self):
        rows = d.cases()
        self.assertEqual(len(set(d.protocol.prompts(rows))), 120)
        self.assertEqual(d.protocol.cases(d.HERE / "cases.json"), rows)
        self.assertEqual(rows[:8], d.review_edit.cases(d.REPLAY))
        self.assertFalse(
            set(d.protocol.prompts(rows[8:]))
            & set(d.review_edit.reports()["before"]["prompts"])
        )
        self.assertEqual(
            [sum(v[3] == k for v in rows[8:]) for k in d.protocol.LABELS], [12, 12, 8]
        )

    def test_selection_only_uses_known_replies(self):
        trusted = {"right": [9, 10, 11, 15], "right_lost": [25, 120]}
        stats = {
            h: {s: copy.deepcopy(trusted) for s in d.STEPS} for h in ("cpu", "gpu")
        }
        self.assertEqual(d.choose(stats), "25")
        stats["gpu"]["25"]["right_lost"].append(24)
        self.assertEqual(d.choose(stats), "50")
        stats["cpu"]["50"]["right"].remove(9)
        self.assertEqual(d.choose(stats), "75")
        stats["gpu"]["75"]["right"].remove(15)
        self.assertIsNone(d.choose(stats))

    def test_score(self):
        rows, data = example()
        data["arms"]["25"]["replies"][2] = "TRUE.\nExplanation"
        stats = d.compare(rows, data["arms"])
        self.assertEqual(stats["25"]["invalid"], [3])
        self.assertEqual(stats["25"]["line_gained"], [3])
        self.assertEqual(stats["25"]["complete"], [])
        self.assertEqual(stats["50"]["right_lost"], [2])
        self.assertEqual(stats["50"]["right_gained"], [3])
        for name, value in (
            ("zero", [1]),
            ("restored", [2]),
            ("25", [True]),
            ("50", [0]),
            ("75", [3, 3]),
        ):
            changed = copy.deepcopy(data["arms"])
            changed[name]["limited"] = value
            with self.assertRaises(ValueError):
                d.compare(rows, changed)

    def test_private_export_checks_all_conditions(self):
        rows, data = example()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            write(p, rows, data)
            self.assertEqual(d.session(p), (rows, data))
            html = dial_reader.page(rows, {"local": data})
            self.assertNotIn("</script><img", html)
            with self.assertRaisesRegex(ValueError, "original adapter"):
                d.export(p, p, "25", p.parent / "unused")
            path = p / "25.json"
            bad = json.loads(path.read_bytes())
            bad["answers"]["replies"][0] = "FALSE"
            path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "saved answer"):
                d.session(p)

    def test_guardrails(self):
        data = d.published()
        data["gpu"]["copies"]["25"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "differ across"):
            d.report(data)
        data["gpu"]["instruction"] = "Change the result"
        with self.assertRaisesRegex(ValueError, "settings"):
            d.audit(data["gpu"], "gpu")
        data["cpu"]["arms"]["100"]["replies"][0] = "altered"
        with self.assertRaisesRegex(ValueError, "did not repeat"):
            d.audit(data["cpu"], "cpu")

    @unittest.skipUnless(__debug__, "Independent verifier uses assertions.")
    def test_rebuild(self):
        report = d.report(d.published())
        verify.verify(report)
        self.assertTrue(report["replicated_loss"])
        report["hosts"]["cpu"]["100"]["right_lost"].remove(15)
        with self.assertRaises(AssertionError):
            verify.verify(report)

    @unittest.skipUnless(
        importlib.util.find_spec("safetensors") and importlib.util.find_spec("torch"),
        "Optional PEFT environment",
    )
    def test_scale_and_export(self):
        import torch
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "adapter"
            src.mkdir()
            rows, data = example()
            a, b = ["proj.lora_" + k + ".weight" for k in "AB"]
            state = {a: torch.tensor([[2.0, 3.0]]), b: torch.tensor([[4.0], [8.0]])}
            save_file(state, str(src / d.adapter.WEIGHTS))
            d.publish(src / d.adapter.CONFIG, {"r": 1})
            d.publish(
                src / d.adapter.MANIFEST,
                {
                    "format": "apostate-lora/1",
                    "base_sha256": data["base"],
                    "files": {
                        f: d.adapter.digest(src / f)
                        for f in (d.adapter.WEIGHTS, d.adapter.CONFIG)
                    },
                },
            )
            data["adapter"] = d.adapter.fingerprint(src)
            trial = root / "trial"
            data["copies"]["25"] = d.scaled(src, trial, data["base"], "25")
            stored = root / "session"
            stored.mkdir()
            write(stored, rows, data)
            out = root / "export"
            d.export(stored, src, "25", out)
            result = load_file(str(out / d.adapter.WEIGHTS))
            self.assertTrue(torch.equal(state[a], result[a]))
            self.assertTrue(torch.equal(state[b] / 4, result[b]))
            self.assertEqual(d.adapter.fingerprint(src), data["adapter"])
            self.assertEqual(d.adapter.fingerprint(trial), d.adapter.fingerprint(out))
            with self.assertRaises(ValueError):
                d.export(stored, src, "25", out)
            with self.assertRaisesRegex(ValueError, "differs"):
                d.export(stored, src, "50", root / "bad")
            self.assertFalse((root / "bad").exists())
