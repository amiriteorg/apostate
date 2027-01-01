# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the ZIP outside the source tree, including score tampering."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import build_kit
import client
import vulgate as v


class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (v.HERE / "vulgate.zip").read_bytes()
        with zipfile.ZipFile(io.BytesIO(cls.raw)) as kit:
            cls.src = {k: kit.read(k) for k in kit.namelist()}

    def invoke(self, raw, *args, runs=None):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Local AI.zip"
            path.write_bytes(raw)
            for name, batch in (runs or {}).items():
                v.r.save(path.parent / name, batch)
            return subprocess.run(
                [sys.executable, "-IBS", str(path), *args],
                cwd=tmp,
                capture_output=True,
                encoding="utf-8",
                timeout=30,
                check=False,
            )

    def test_replay(self):
        result = self.invoke(self.raw)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Verified 1,024 replies", result.stdout)
        self.assertIn("64 quotation checks", result.stdout)
        self.assertIn("reversed evidence/board/0/board", result.stdout)

    def test_portable(self):
        self.assertEqual(self.raw, build_kit.archive(dict(reversed(self.src.items()))))
        self.assertEqual(self.src["index.html"], (v.HERE / "index.html").read_bytes())
        self.assertTrue(
            all(
                not Path(k).is_absolute() and ".." not in Path(k).parts
                for k in self.src
            )
        )
        self.assertFalse(any(k.endswith((".safetensors", ".pt")) for k in self.src))

    def test_compare(self):
        rows = [json.loads(line) for line in self.src["answers.jsonl"].splitlines()]
        files = {}
        for name in ("qwen", "olmo"):
            files[name + ".json"] = {
                "config": client.config(name, 8080, "evidence/board/0"),
                "replies": [
                    {k: x[k] for k in ("id", "text", "finish")}
                    for x in rows
                    if x["model"] == name and x["id"].startswith("evidence/board/0/")
                ],
            }
        result = self.invoke(self.raw, "compare", "qwen.json", "olmo.json", runs=files)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("reversed evidence/board/0/board", result.stdout)
        self.assertIn("Same readable choice", result.stdout)
        files["qwen.json"]["replies"].pop()
        result = self.invoke(self.raw, "score", "qwen.json", runs=files)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--resume", result.stderr)

    def test_reject_edits(self):
        for key, edit in (
            ("data/qwen/0.json", lambda x: x.reverse()),
            ("data/muse/1.json", lambda x: x.pop()),
            ("data/olmo/0.json", lambda x: x[0].update(text="EDITED")),
            ("data/interdict/checks.json", lambda x: x.update(inputs={})),
            ("data/quotes/checks.json", lambda x: x["inputs"].pop()),
            ("data/quotes/replies.json", lambda x: x[0].update(text="X")),
            ("reference.json", lambda x: x["muse"].pop()),
            ("scores.json", lambda x: x.update(predictions={})),
            ("pins.json", lambda x: x.update(digest="bad")),
        ):
            with self.subTest(key=key):
                obj = json.loads(self.src[key])
                edit(obj)
                result = self.invoke(
                    build_kit.archive({**self.src, key: json.dumps(obj).encode()})
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Check the kit", result.stderr)


if __name__ == "__main__":
    unittest.main()
