# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise the published ZIP in an empty directory, isolated from this checkout."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import bench
import release
import rubric as r


class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (r.HERE / "rubric.zip").read_bytes()
        with zipfile.ZipFile(io.BytesIO(cls.raw)) as kit:
            cls.src = {k: kit.read(k) for k in kit.namelist()}

    def invoke(self, raw, *args, runs=None):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Local AI.zip"
            path.write_bytes(raw)
            for name, batch in (runs or {}).items():
                r.save(path.parent / name, batch)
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
        self.assertIn("1,280 free replies", result.stdout)
        self.assertIn("512 Qwen token records", result.stdout)
        self.assertIn("failed the intervention rule", result.stdout)
        self.assertIn("switches 19/128", result.stdout)
        self.assertIn("unreadable 1  ·  unfinished 0", result.stdout)
        self.assertIn("Survey case alone", result.stdout)

    def test_portable(self):
        self.assertEqual(self.raw, release.archive(dict(reversed(self.src.items()))))
        self.assertEqual(self.src["index.html"], (r.HERE / "index.html").read_bytes())
        self.assertTrue(
            all(
                not Path(k).is_absolute() and ".." not in Path(k).parts
                for k in self.src
            )
        )
        self.assertFalse(any(k.endswith((".safetensors", ".pt")) for k in self.src))

    def test_score_and_compare(self):
        rows = [json.loads(line) for line in self.src["answers.jsonl"].splitlines()]
        files = {}
        for name in ("qwen", "muted"):
            files[name + ".json"] = {
                "config": bench.config(name, "visibility", 8080),
                "replies": [
                    {k: v[k] for k in ("id", "text", "finish")}
                    for v in rows
                    if v["id"].startswith("visibility/") and v["model"] == name
                ],
            }
        proc = self.invoke(self.raw, "compare", "qwen.json", "muted.json", runs=files)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("visibility/user/1/user", proc.stdout)
        self.assertIn("pairs gained", proc.stdout)
        files["qwen.json"]["replies"].pop()
        proc = self.invoke(self.raw, "score", "qwen.json", runs=files)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--resume", proc.stderr)

    def test_reject_edits(self):
        for key, edit in (
            ("data/qwen/qwen-0.json", lambda a: a.reverse()),
            ("data/repeat/muse/topic.json", lambda a: a.pop()),
            ("data/qwen/muted-1.json", lambda a: a[0].update(text="EDITED")),
            ("data/olmo/olmo-1.json", lambda a: a.pop()),
            ("data/muse/checks.json", lambda a: a.update(inputs={})),
            ("data/interdict/checks.json", lambda a: a.update(revision="wrong")),
            ("data/qwen/checks.json", lambda a: a["batches"][0].update(after=[])),
            (
                "data/qwen/qwen-1-tokens.json",
                lambda a: a[0]["inside"].update(wanted=1e4),
            ),
            ("scores.json", lambda a: a["ranks"].update(passes=True)),
        ):
            with self.subTest(key=key):
                data = json.loads(self.src[key])
                edit(data)
                result = self.invoke(
                    release.archive({**self.src, key: json.dumps(data).encode()})
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Check the kit", result.stderr)


if __name__ == "__main__":
    unittest.main()
