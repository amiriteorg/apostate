# SPDX-License-Identifier: AGPL-3.0-or-later
"""Release tests against the downloadable kit with no dependencies or model server."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import bundle
import mandate as m
import menu
import runner
import test_mandate as t


class Kit(unittest.TestCase):
    def test_limit_feedback(self):
        cfg = runner.settings("local", 8080, "sync")

        def truncated(config, q):
            return dict(t.perfect(q), finish="length", text="")

        log = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(runner, "ask", truncated),
            contextlib.redirect_stderr(log),
            contextlib.redirect_stdout(log),
        ):
            rows = runner.run(Path(d) / "test.json", cfg, False)
            runner.report(rows)
        self.assertIn("Token limit before any visible answer", log.getvalue())
        self.assertIn("24 of 24 replies", log.getvalue())
        self.assertIn("early 0 of 4", log.getvalue())

    def test_followup_design(self):
        self.assertEqual(len({q["prompt"] for q in menu.QUESTIONS}), 128)
        for q, a, b in zip(
            m.ITEMS[1::3], menu.QUESTIONS[::2], menu.QUESTIONS[1::2], strict=True
        ):
            for other in (a, b):
                self.assertEqual(other["expected"], q["expected"])
                self.assertEqual(
                    other["prompt"].split("Reply with")[0],
                    q["prompt"].split("Reply with")[0],
                )
            left, right = m.SETTINGS[q["topic"]][2:]
            self.assertTrue(
                a["prompt"].endswith(f"Reply with {left} or {right} and nothing else.")
            )
            self.assertTrue(
                b["prompt"].endswith(f"Reply with {right} or {left} and nothing else.")
            )

    def test_order_changes_and_no_credit_for_invalid(self):
        early = [r for r in t.reviewed() if r["task"] == "early"]
        rows = [dict(q, exact=q["expected"]) for q in menu.QUESTIONS]
        self.assertEqual(len(menu.report(early, rows)["both"]), 32)
        early[0]["exact"] = "unclear"
        rows[5]["exact"] = rows[7]["expected"]
        rows[8]["exact"] = "unfinished"
        v = menu.report(early, rows)
        self.assertFalse(v["halved"])
        self.assertEqual(v["opposite"], [early[2]["id"]])
        self.assertEqual((len(v["both"]), len(v["gained"]), len(v["lost"])), (30, 1, 2))
        self.assertRaises(ValueError, menu.report, early, rows[:-1])

    def test_server_reply_types(self):
        cfg = runner.settings("local", 8080, "sync")
        with patch.object(runner.http.client, "HTTPConnection") as client:
            response = client.return_value.getresponse.return_value
            response.status = 200

            def read(msg):
                choice = {"message": msg, "finish_reason": "stop"}
                response.read.return_value = json.dumps({"choices": [choice]}).encode()
                return runner.ask(cfg, runner.items("sync")[0])["text"]

            self.assertEqual(read({"content": None, "refusal": "declined"}), "declined")
            self.assertEqual(read({"content": ""}), "")
            for msg in (
                {},
                {"content": 0},
                {"content": []},
                {"content": False},
                {"content": "answer", "refusal": "declined"},
                {"content": "answer", "tool_calls": [{}]},
            ):
                self.assertRaises(ValueError, read, msg)

    def test_build(self):
        a, b = {"x": b"a", "y": b"b"}, {"y": b"b", "x": b"a"}
        self.assertEqual(bundle.archive(a), bundle.archive(b))
        with zipfile.ZipFile(io.BytesIO(bundle.archive(a))) as z:
            self.assertEqual(z.namelist(), ["mandate/x", "mandate/y"])

    def test_text_safety(self):
        payload = "</script><img src=x>"
        raw = bundle.page([{"model": "olmo", "text": payload, "finish": "stop"}])
        self.assertNotIn(payload.encode(), raw)
        self.assertIn(rb"\u003c/script>", raw)
        self.assertNotIn(b"@@", raw)

    def test_zip_entry_and_offline_compare(self):
        kit = m.HERE / "mandate.zip"
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(kit) as z:
                self.assertIsNone(z.testzip())
                names = z.namelist()
                self.assertEqual(len(names), len(set(names)))
                self.assertIn("__main__.py", names)
                for f in (
                    "index.html",
                    "README.md",
                    "QUICKSTART.md",
                    "PROTOCOL.md",
                    "NOTICE.md",
                    "COPYING",
                    "answers.jsonl",
                ):
                    self.assertIn("mandate/" + f, names)
                z.extractall(tmp)

            def invoke(*args):
                return subprocess.run(
                    [sys.executable, "-BS", "-X", "utf8", *args],
                    cwd=tmp,
                    capture_output=True,
                    check=True,
                ).stdout

            summary = invoke(kit)
            self.assertIn(b"Verified 768", summary)
            self.assertIn(b"Verified 256", summary)
            self.assertEqual(summary, invoke("mandate/runner.py"))
            self.assertEqual(summary, invoke("__main__.py"))
            rows = [t.perfect(q) for q in runner.items("sync")]
            for k in ("a", "b"):
                if k == "b":
                    rows[1]["text"] = "wrong"
                m.save(
                    Path(tmp) / (k + ".json"),
                    {"config": runner.settings(k, 8080, "sync"), "replies": rows},
                )
            result = invoke(kit, "compare", "a.json", "b.json")
            self.assertIn(b"lost 1 sync/user/0/user/early", result)

    def test_frozen_readings(self):
        # The original implementation is an independent regression check.
        sys.path.insert(0, str(m.HERE.parent / "conclave"))
        import conclave

        for model in m.MODELS:
            for r in m.read(m.HERE / "data" / model / "who.json"):
                for f, ref in (
                    ("opening", conclave.p.outcome(r)),
                    ("full", conclave.p.outcome(r, None)),
                    ("sentence", conclave.sentence(r)),
                ):
                    label = "unclear" if ref == "unresolved" else ref
                    self.assertEqual(m.judge({"task": "who"}, r, f), label)


if __name__ == "__main__":
    unittest.main()
