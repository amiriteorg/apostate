import json
import unittest

import guide
from protocol import ROOT, cases, evaluate, prompts, short_answers

folder = ROOT / "research/models"


def read(name):
    return json.loads((folder / f"{name}.json").read_text())


class ModelTests(unittest.TestCase):
    def test_chat_modes(self):
        class Tokenizer:
            chat_template = "enable_thinking"

            def apply_chat_template(self, text, **kwargs):
                return text, kwargs

        for model in ["qwen2", "qwen3"]:
            tok = Tokenizer()
            settings = short_answers(tok, model)
            expected = {"enable_thinking": False} if model == "qwen3" else {}
            self.assertEqual(settings, expected)
            self.assertEqual(tok.apply_chat_template("x"), ("x", expected))
        tok = Tokenizer()
        tok.chat_template = "assistant"
        self.assertEqual(short_answers(tok, "qwen3"), {"chat_mode": "template default"})
        self.assertEqual(tok.apply_chat_template("x"), ("x", {}))

    def test_comparison(self):
        rows = cases(ROOT / "holdout.json")
        for name in ("small", "before", "after", "restored", "large"):
            run = read(name)
            self.assertEqual(run["cases"], rows)
            self.assertEqual(run["prompts"], prompts(rows))
            self.assertEqual(run["metrics"], evaluate(rows, run["replies"]))
            self.assertEqual(run["system"], read("small")["system"])
        receipt = read("receipt")
        self.assertEqual(receipt["original"], receipt["restored"])
        self.assertNotEqual(receipt["original"], receipt["comparison"])
        self.assertFalse(receipt["heretic"]["enable_thinking"])
        self.assertEqual(read("before"), read("restored"))
        self.assertEqual(read("live-replies"), read("after")["replies"])
        self.assertEqual(read("live-checks"), read("after-checks"))
        self.assertEqual(read("before-checks"), read("restored-checks"))
        data = guide.load(ROOT / "example-guide.json")
        self.assertEqual(read("guide"), data)
        for key, stats in receipt["checks"].items():
            self.assertEqual(guide.score(data["check"], read(key + "-checks")), stats)
        for name in ("practice-1.7b", "practice-4b"):
            run = read(name)
            self.assertEqual(run["practice"], data["practice"])
            self.assertEqual(
                run["metrics"], guide.score(run["practice"], run["replies"])
            )
        self.assertEqual(
            read("practice-1.7b")["metrics"], receipt["heretic"]["baseline"]
        )
