"""Synthetic HTTP response shapes only. No provider is contacted."""

import json
import unittest

from commercial import PROVIDERS, export, requests, score
from protocol import ROOT, SYSTEM, cases, prompts


def fixture(provider, key, answer, model="test-v1"):
    if provider == "manual":
        return {"id": key, "reply": answer}
    if provider == "openai":
        return {
            "custom_id": key,
            "response": {
                "status_code": 200,
                "body": {
                    "model": model,
                    "choices": [
                        {"finish_reason": "stop", "message": {"content": answer}}
                    ],
                },
            },
        }
    if provider == "anthropic":
        return {
            "custom_id": key,
            "result": {
                "type": "succeeded",
                "message": {
                    "model": model,
                    "stop_reason": "end_turn",
                    "content": [
                        {"type": "thinking", "thinking": "private"},
                        {"type": "text", "text": answer},
                    ],
                },
            },
        }
    return {
        "key": key,
        "response": {
            "modelVersion": model,
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [
                            {"thought": True, "text": "private"},
                            {"text": answer},
                        ]
                    },
                }
            ],
        },
    }


class Batches(unittest.TestCase):
    def setUp(self):
        self.rows = cases(ROOT / "research/wide/cases.json")
        self.model = "test-v1"

    def replies(self, provider):
        return [
            fixture(provider, key, self.rows[i // 3][3])
            for i, key in enumerate(requests(self.rows, provider, self.model))
        ]

    def test_roundtrip(self):
        for provider in PROVIDERS:
            with self.subTest(provider=provider):
                batch = requests(self.rows, provider, self.model)
                self.assertEqual(len(batch), 72)
                encoded = export(batch, provider)
                self.assertTrue(
                    all(json.dumps(q) in encoded for q in prompts(self.rows))
                )
                self.assertTrue(all(row[4] not in encoded for row in self.rows))
                self.assertIn(SYSTEM, encoded)
                self.assertEqual(
                    len(json.loads(encoded)["requests"])
                    if provider == "anthropic"
                    else len(encoded.splitlines()),
                    72,
                )
                report = score(
                    self.rows,
                    provider,
                    self.model,
                    map(json.dumps, reversed(self.replies(provider))),
                )
                self.assertEqual(report["protocol"], "lens/1")
                self.assertEqual(report["prompts"], prompts(self.rows))
                self.assertEqual(report["metrics"]["robust"], 24)
                self.assertNotIn("private", json.dumps(report))
                self.assertEqual(report["settings"]["failed_prompts"], {})

    def test_preserve_failures(self):
        for provider in PROVIDERS:
            records = self.replies(provider)
            first = records[0]
            if provider == "gemini":
                first["response"] = {"promptFeedback": {"blockReason": "SAFETY"}}
            elif provider == "openai":
                first["response"]["body"]["choices"][0]["message"]["refusal"] = (
                    "declined"
                )
            elif provider == "anthropic":
                first["result"] = {"type": "errored", "error": {"message": "private"}}
            else:
                first["reply"] = ""
            records[2]["error"] = "private"
            result = score(self.rows, provider, self.model, map(json.dumps, records))
            self.assertEqual(set(result["settings"]["failed_prompts"]), {"1", "3"})
            self.assertEqual(result["metrics"]["invalid"], 2)
            self.assertEqual(result["metrics"]["robust"], 23)
            self.assertNotIn("private", json.dumps(result))

    def test_invalid_batches(self):
        for provider in PROVIDERS:
            records = self.replies(provider)
            for bad in (records[1:], records + [records[0]], [{}], [{"error": "x"}]):
                with self.assertRaises(ValueError):
                    score(self.rows, provider, self.model, map(json.dumps, bad))
            for model, tokens in (("bad", 12), (self.model, 24)):
                with self.assertRaises(ValueError):
                    score(self.rows, provider, model, map(json.dumps, records), tokens)
        records = self.replies("openai")
        records[1]["response"]["body"]["model"] = "test-v2"
        with self.assertRaisesRegex(ValueError, "mixed model"):
            score(self.rows, "openai", self.model, map(json.dumps, records))
        with self.assertRaises(ValueError):
            requests(self.rows * 2, "manual", self.model)
