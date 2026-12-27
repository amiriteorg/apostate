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
