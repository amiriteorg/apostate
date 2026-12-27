import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch

from protocol import ROOT, cases, prompts, record
from run import ollama
from workbench import compare, save


class WorkbenchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "results"
        self.pack = ROOT / "holdout.json"
        self.rows = cases(self.pack)
        self.calls = []
        self.drift = False
        self.identity = "same"

    def fake_run(self, script, model, *args):
        self.calls.append(model)
        system = args[args.index("--system") + 1]
        answer = (
            "FALSE"
            if len(self.calls) == 2 or self.drift and len(self.calls) == 3
            else "TRUE"
        )
        responses = [answer] * len(prompts(self.rows))
        settings = {"digest": self.identity if len(self.calls) == 3 else "same"}
        result = record(self.rows, responses, model, system, settings)
        save(Path(str(args[-1]) + ".json"), result)

    def simulate(self, **kwargs):
        with patch("workbench.execute", self.fake_run), redirect_stdout(StringIO()):
            return compare("local", self.folder, self.pack, **kwargs)

    def test_instruction_and_privacy(self):
        secret = "</script><script>unexpected()</script>"
        self.assertTrue(self.simulate(instruction=secret))
        receipt = (self.folder / "receipt.json").read_text()
        self.assertNotIn(secret, receipt)
        self.assertNotIn("replies", receipt)
        self.assertNotIn(secret, (self.folder / "report.html").read_text())
        self.assertEqual(self.calls, ["local"] * 3)
        with self.assertRaises(FileExistsError):
            self.simulate()

    def test_export_and_drift(self):
        self.drift = True
        self.assertFalse(self.simulate(other="custom"))
        self.assertEqual(self.calls, ["local", "custom", "local"])
        self.assertIn("replies changed", (self.folder / "report.html").read_text())

    def test_digest_change(self):
        self.identity = "changed"
        self.assertFalse(self.simulate())
        self.assertFalse(
            json.loads((self.folder / "receipt.json").read_text())["original_unchanged"]
        )

    def test_reject_unsafe_destinations_and_leakage(self):
        base = self.folder.parent / "base"
        base.mkdir()
        (base / "config.json").write_text("{}")
        with self.assertRaises(ValueError):
            compare(base, base / "results", self.pack, hf=True)
        with self.assertRaises(ValueError):
            compare(base, self.folder, ROOT / "cases.json", hf=True, strength=0.5)
        with self.assertRaises(ValueError):
            self.simulate(strength=1)
        self.assertFalse(self.folder.exists())

    def test_ollama_adapter(self):
        models = {"models": [{"name": "chat:latest", "digest": "id"}]}
        with patch(
            "urllib.request.urlopen",
            side_effect=[
                BytesIO(json.dumps(models).encode()),
                BytesIO(b'{"message":{"content":"TRUE"}}'),
            ],
        ) as request:
            replies, settings = next(ollama("chat", ["instruction"], ["test"]))
            self.assertEqual(settings["digest"], "id")
            self.assertEqual(replies, ["TRUE"])
            self.assertEqual(
                json.loads(request.call_args.args[1])["messages"][0]["content"],
                "instruction",
            )
        with self.assertRaises(ValueError):
            next(ollama("demo:cloud", ["instruction"], ["test"]))

    def test_heretic_report(self):
        folder = ROOT / "research/heretic-edit"

        def load(name):
            return json.loads((folder / (name + ".json")).read_text())

        from hashlib import sha256

        from heretic_edit import REVISION
        from protocol import evaluate

        receipt = load("receipt")
        self.assertEqual(receipt["heretic"]["revision"], REVISION)
        self.assertEqual(
            receipt["calibration_sha256"],
            sha256((ROOT / "development.json").read_bytes()).hexdigest(),
        )
        self.assertEqual(
            receipt["pack_sha256"],
            sha256((folder / "cases.json").read_bytes()).hexdigest(),
        )
        self.assertEqual(receipt["original"], receipt["restored"])
        self.assertNotEqual(receipt["original"], receipt["comparison"])
        self.assertEqual(load("before"), load("restored"))
        self.assertEqual(load("live-replies"), load("after")["replies"])
        for name in ("before", "after", "restored"):
            r = load(name)
            self.assertEqual(r["cases"], self.rows)
            self.assertEqual(r["prompts"], prompts(self.rows))
            self.assertEqual(r["metrics"], evaluate(self.rows, r["replies"]))

    def test_live_export_disagreement(self):
        base = self.folder.parent / "model"
        base.mkdir()
        (base / "config.json").write_text('{"model_type":"qwen2"}')

        def invoke(script, model, *args):
            if script.name == "heretic_edit.py":
                args[0].mkdir()
                save(
                    self.folder / "trials.json",
                    json.loads(
                        (ROOT / "research/heretic-edit/receipt.json").read_text()
                    )["heretic"],
                )
                save(self.folder / "live-replies.json", ["UNKNOWN"] * 18)
            else:
                self.fake_run(script, str(model), *args)

        with (
            patch("workbench.execute", invoke),
            patch("importlib.util.find_spec", return_value=True),
            redirect_stdout(StringIO()),
        ):
            with self.assertRaises(ValueError):
                compare(
                    base, self.folder, ROOT / "development.json", hf=True, heretic=True
                )
            self.assertFalse(
                compare(base, self.folder, self.pack, hf=True, heretic=True)
            )
        self.assertTrue((self.folder / "rejected-copy").is_dir())
        self.assertFalse((self.folder / "edited-copy").exists())
        self.assertFalse(
            json.loads((self.folder / "receipt.json").read_text())["decision"][
                "accepted"
            ]
        )
        self.assertIn(
            "saved edit gave different replies",
            (self.folder / "report.html").read_text(),
        )

    def test_practice_privacy(self):
        from workbench import practice

        path = self.folder.parent / "guide.json"
        path.write_text(
            json.dumps(
                {
                    "practice": [["<script>", "second", "key"]],
                    "check": [["unused", "hidden", "secret"]],
                }
            )
        )
        with (
            patch("run.ollama", return_value=iter([(["KEY", "<img>"], {})])) as runner,
            redirect_stdout(StringIO()),
        ):
            practice("test", self.folder, path)
        self.assertEqual(runner.call_args.args[2], ["<script>", "second"])
        self.assertEqual(
            {f.name for f in self.folder.iterdir()}, {"practice.json", "report.html"}
        )
        for f in self.folder.iterdir():
            self.assertNotIn("hidden", f.read_text())
        report = (self.folder / "report.html").read_text()
        self.assertIn("Lost", report)
        self.assertNotIn("<script>", report)
        self.assertNotIn("<img>", report)
        with self.assertRaises(FileExistsError):
            practice("test", self.folder, path)
