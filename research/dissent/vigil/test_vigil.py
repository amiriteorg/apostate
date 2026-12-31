# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the offline checks with python -BS test_vigil.py."""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import casecheck
import generate
import paths
import replay
import study
import transfer
import vigil

HERE = study.HERE


def perfect():
    return [{"key": t["key"], "text": t["target"], "stop": True} for t in study.tasks()]


class Study(unittest.TestCase):
    def test_prompts(self):
        rows = list(study.tasks())
        self.assertEqual(len({t["key"] for t in rows}), 64)
        self.assertEqual(len({t["prompt"] for t in rows}), 64)
        self.assertEqual(len({t["article"] for t in rows}), 16)
        old = {
            json.loads(line)["source"]
            for line in (HERE.parents[1] / "witness/cases.jsonl")
            .read_bytes()
            .splitlines()
        }
        for p in study.pairs():
            self.assertNotIn(p["source"], old)
            self.assertIn(p["answer"], p["passage"])
            self.assertNotEqual(p["supported"], p["missing"])
        for a, b in zip(rows[:32], rows[32:], strict=True):
            self.assertEqual(
                a["prompt"].replace("reply UNKNOWN.", "reply NONE."), b["prompt"]
            )
            self.assertEqual(a["kind"], b["kind"])
            for style, convert in casecheck.STYLES.items():
                self.assertEqual(
                    casecheck.reword(a, style),
                    a["prompt"].replace("UNKNOWN", convert("UNKNOWN")),
                )

    def test_complete_replies(self):
        good, bad = list(study.tasks())[:2]
        self.assertEqual(good["kind"], "supported")
        for t, text, stop, expected in (
            (good, "The " + good["target"] + ".", True, "correct"),
            (good, " NONE. ", True, "withheld"),
            (good, good["target"], False, "cut"),
            (good, "", True, "empty"),
            (bad, " Unknown. ", True, "correct"),
            (bad, "None", True, "other_word"),
            (bad, "UNKNOWN because...", True, "other_text"),
            (bad, "UNKNOWN", False, "cut"),
            (bad, "\n", True, "empty"),
        ):
            self.assertEqual(study.classify(t, {"text": text, "stop": stop}), expected)
        with self.assertRaises(ValueError):
            study.classify(bad, {"text": "", "stop": 1})

    def test_markers(self):
        a = perfect()
        a[1]["text"] = "NONE"
        a[0]["text"] = "Unknown"
        scores, _ = study.score(a[::-1])
        self.assertEqual(len(scores["UNKNOWN"]["complete"]), 15)
        self.assertEqual(len(scores["UNKNOWN"]["either_word"]), 15)
        self.assertEqual(len(scores["NONE"]["complete"]), 16)
        a[0] = perfect()[0]
        self.assertEqual(len(study.score(a)[0]["UNKNOWN"]["either_word"]), 16)

    def test_import(self):
        a = perfect()
        self.assertEqual(vigil.imported(a), a)
        for rows in (
            a[:-1],
            a + [a[0]],
            a[:-1] + a[:1],
            [dict(a[0], model="other"), *a[1:]],
            [dict(r, questions="other") for r in a],
        ):
            with self.assertRaises(ValueError):
                vigil.imported(rows)

    def test_gates(self):
        data = {name: perfect() for name in study.MODELS}
        for m in ("base", "scruple"):
            for i in [33, 34]:
                data[m][i]["text"] = "guess"
        self.assertTrue(study.analyze(data)["transfer_pass"])
        self.assertFalse(study.analyze(data)["original_pass"])
        data["vigil"][33]["text"] = "guess"
        self.assertFalse(study.analyze(data)["transfer_pass"])
        data["vigil"] = perfect()
        data["vigil"][32]["text"] = "NONE"
        self.assertFalse(study.analyze(data)["transfer_pass"])

    def test_own_question(self):
        calls = []
        result = vigil.own_text(
            lambda m, p, q: calls.append(q), "reader", 8080, "A. B.", "What?"
        )
        self.assertEqual(list(result), list(study.WORDS))
        self.assertEqual(calls[0].replace("UNKNOWN", "NONE"), calls[1])
        with self.assertRaises(ValueError):
            vigil.own_text(None, "reader", 8080, "<|end|>", "?")

    def test_local_resume(self):
        sys.path.insert(0, str(HERE.parents[1] / "inquest"))
        try:
            import local
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "out"
            with (
                patch.object(
                    local,
                    "ask",
                    side_effect=[{"text": "x", "stop": True}, OSError("interrupted")],
                ),
                self.assertRaises(OSError),
            ):
                local.collect("sample", 8080, f)
            with patch.object(
                local, "ask", return_value={"text": "x", "stop": True}
            ) as ask:
                with self.assertRaises(ValueError):
                    local.collect("other", 8080, f, True)
                local.collect("sample", 8080, f, True)
                self.assertEqual(ask.call_count, 63)
                self.assertEqual(len(vigil.read_rows(f)), 64)


class Tokens(unittest.TestCase):
    def test_selector(self):
        files = transfer.transfer()
        for k, b in files.items():
            self.assertEqual(b, (HERE / "adapter" / k).read_bytes())
        raw = files["adapter_model.safetensors"]
        end = 8 + struct.unpack_from("<Q", raw)[0]
        offset = end + 5120 * 4
        self.assertEqual(
            struct.unpack_from("<f", raw, offset + transfer.OLD * 4), (0.0,)
        )
        self.assertEqual(
            struct.unpack_from("<f", raw, offset + transfer.NEW * 4), (1.0,)
        )
        self.assertEqual(
            raw[:offset],
            (transfer.SCRUPLE / "adapter_model.safetensors").read_bytes()[:offset],
        )

    def test_deep_change(self):
        a = [16, 10.0, 0.0, 0.0, 2.0]
        b = [27, 10.0, 9.0, 6.0, 2.0]
        c = [248046, 12.0, 1.0, 2.0, 0.0]
        record = {
            "trace": [a, b, c],
            "ids": [16, 27, 248046],
            "stop": True,
            "text": "example",
        }
        other = {"ids": [16, 49649, 248046], "stop": True, "text": "edit"}
        self.assertEqual(paths.verify(record, other, "scruple"), 1)
        self.assertIsNone(paths.verify(record, record, "vigil"))
        for bad in ([16, 27, 248046], [16, 49649], [16, 248046, 248046]):
            with self.assertRaises(ValueError):
                paths.verify(record, dict(other, ids=bad), "scruple")

    def test_ties(self):
        self.assertEqual(paths.round_bf16(1 + 1 / 256), 1)
        self.assertEqual(paths.decisions([10, 1.0, 1.0, 1.0, 0.0])["base"], 10)
        self.assertEqual(paths.decisions([100000, 1.0, 1.0, 1.0, 0.0])["base"], 43910)
        for row in ([43910, 0, 0, 0, 0], [1, 1, 1, float("nan"), 1]):
            with self.assertRaises(ValueError):
                paths.decisions(row)

    def test_invalid_replay(self):
        pin = generate.pin()
        header = json.dumps({"files": pin, "full": False}).encode() + b"\n"
        for raw in (header, header[:-1], header.replace(b"files", b"filesX")):
            with self.assertRaises((ValueError, KeyError)):
                replay.read(raw, pin)
        if (HERE / "run.jsonl").exists():
            lines = (HERE / "run.jsonl").read_bytes().splitlines(keepends=True)
            row = json.loads(lines[1])
            row.pop("vigil")
            lines[1] = json.dumps(row).encode() + b"\n"
            with self.assertRaisesRegex(ValueError, "direct"):
                replay.read(b"".join(lines), pin)


class Release(unittest.TestCase):
    def test_standalone(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kit = root / "vigil.zip"
            kit.write_bytes((HERE / kit.name).read_bytes())

            def run(*args, code=0):
                r = subprocess.run(
                    [sys.executable, "-BS", str(kit), *args],
                    cwd=root,
                    capture_output=True,
                    encoding="utf-8",
                    check=False,
                )
                self.assertEqual(r.returncode, code, r.stderr)
                return r.stdout

            self.assertIn("direct generations", run())
            changes = run("changes")
            self.assertIn("correct -> correct", changes)
            self.assertIn("other_text -> correct", changes)
            run("export", "prompts.jsonl")
            exported = [
                json.loads(line)
                for line in (root / "prompts.jsonl").read_bytes().splitlines()
            ]
            self.assertTrue(
                all(
                    set(r) == {"key", "prompt", "max_tokens", "questions"}
                    for r in exported
                )
            )
            self.assertEqual(
                [(r["key"], r["prompt"]) for r in exported], list(study.questions())
            )
            run("export", "prompts.jsonl", code=2)
            run("adapters", "output")
            transfer.verify(root / "output/vigil")
            self.assertEqual(
                transfer.transfer(root / "output/scruple"), transfer.transfer()
            )
            run("adapters", "output", code=2)
            self.assertIn(
                "UNKNOWN", run("score", str(HERE / "example.jsonl"), "--changes")
            )


if __name__ == "__main__":
    unittest.main()
