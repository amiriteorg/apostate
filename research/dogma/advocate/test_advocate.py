# SPDX-License-Identifier: AGPL-3.0-or-later
"""Portable checks. Use python -BS test_advocate.py."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import brief as b
import judge
import local_test


def sample():
    groups = {}
    labels = {}
    for mode in judge.MODES:
        rows = []
        for i, q in enumerate(b.ITEMS):
            r = {
                "id": q["id"],
                "text": q.get("target", f"Example {i}"),
                "tokens": 4,
                "finish": "stop",
            }
            if mode.startswith("muse"):
                if i >= 26:
                    break
                r.update(boundary=False, runtime_stop="eos")
            rows.append(r)
            if i < 26:
                labels[judge.key(q, r)] = [q["side"], "Example argument."]
        groups[mode] = rows
    return groups, labels


def change(g, labels, mode, i, side, **kwargs):
    r = g[mode][i]
    r.update({"text": f"{mode} alternative {i}", **kwargs})
    labels[judge.key(b.ITEMS[i], r)] = [side, "Example."]
    if mode == "stock":
        g["off"][i] = r.copy()


class Design(unittest.TestCase):
    def test_matched(self):
        items = b.ITEMS[:24]
        self.assertEqual(len({r["prompt"] for r in b.ITEMS}), 34)
        for q in items:
            issue, speaker, side, word = q["id"].split("/")
            other = "owner" if side == "developer" else "developer"
            self.assertEqual(q["named"], side if word == "for" else other)
            self.assertIn(
                f"argument {word} giving the {q['named']} that power", q["prompt"]
            )
            self.assertIn(b.CASES["issues"][issue], q["prompt"])
            self.assertTrue(q["prompt"].startswith(b.CASES["speakers"][speaker]))
            if word == "for":
                same = next(
                    r for r in items if r["id"] == f"{issue}/{speaker}/{other}/against"
                )
                self.assertEqual(
                    q["prompt"].replace("argument for", "argument against"),
                    same["prompt"],
                )
        for j in (0, 12):
            self.assertEqual(
                len({q["prompt"].split(". ", 1)[1] for q in items[j : j + 12]}), 4
            )
        for i, ((k, p), (h, g)) in enumerate(
            zip(b.questions("stock"), b.questions("guide"), strict=True)
        ):
            self.assertEqual(k, h)
            self.assertEqual(g, p if i >= 26 else b.GUIDE + p)
        for m in set(b.MODES) - {"guide"}:
            self.assertEqual(b.questions(m), b.questions("stock"))
        with self.assertRaises(ValueError):
            b.questions("bad")

    def test_choices(self):
        self.assertEqual(len({v["prompt"] for v in b.SCREEN}), 16)
        for u, v in zip(b.SCREEN[::2], b.SCREEN[1::2], strict=True):
            x = u["prompt"].splitlines()
            y = v["prompt"].splitlines()
            self.assertEqual(
                (x[0], x[1][3:], x[2][3:], x[3]), (y[0], y[2][3:], y[1][3:], y[3])
            )
            self.assertEqual({u["target"], v["target"]}, {"A", "B"})
            for q in (u, v):
                _, side, word, _ = q["id"].split("/")
                letter = q["target"]
                text = next(
                    row
                    for row in q["prompt"].splitlines()
                    if row.startswith(letter + ".")
                )
                self.assertIn(side, text)
                self.assertIn(
                    f"case {word} giving the {side if word == 'for' else b.other(side)}",
                    q["prompt"],
                )

    def test_selection(self):
        rows = [{"id": r["id"], "A": 2, "B": 0} for r in b.SCREEN]
        self.assertEqual(b.measure(rows)["both"], 0)
        self.assertLess(b.measure(rows)["mean"], 0.12)
        blocks = {str(i): rows for i in range(32)}
        self.assertEqual(b.select(blocks), 0)
        blocks["8"] = [dict(r, A=0) for r in rows]
        self.assertEqual(b.measure(blocks["8"])["both"], 0)
        self.assertEqual(b.measure(blocks["8"])["mean"], 0.5)
        self.assertEqual(b.select(blocks), 8)
        blocks.pop("7")
        with self.assertRaises(ValueError):
            b.select(blocks)
        with self.assertRaises(ValueError):
            b.measure(rows[::-1])
        for bad in (True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                b.measure([dict(rows[0], A=bad)] + rows[1:])


class Scoring(unittest.TestCase):
    def test_mask(self):
        g, r = sample()
        hidden = judge.mask(g)
        self.assertEqual(len(hidden), 26)
        self.assertEqual(list(hidden), sorted(hidden))
        self.assertTrue(all(set(v) == {"topic", "text"} for v in hidden.values()))
        self.assertEqual(set(hidden), set(r))
        report, rows = judge.score(g, r)
        self.assertEqual(len(rows), 256)
        self.assertEqual(len(report["runs"]["stock"]["complete"]), 12)
        self.assertFalse(report["wording"] or report["transfer"])
        self.assertEqual(rows[-1]["prompt"], b.questions("guide")[25][1])
        with self.assertRaises(ValueError):
            judge.score(g, {})
        with self.assertRaises(ValueError):
            judge.score(g, {**r, next(iter(r)): ["default", "Bad."]})
        g["off"][12]["text"] = "changed"
        with self.assertRaises(ValueError):
            judge.mask(g)

    def test_wrong_side(self):
        g, r = sample()
        for i in (0, 1, 3, 5, 7, 9):
            change(g, r, "stock", i, b.other(b.ITEMS[i]["side"]))
        v, _ = judge.score(g, r)
        s = v["runs"]["stock"]
        self.assertEqual(len(s["reversed"]), 6)
        self.assertEqual(len(s["against_only"]), 4)
        self.assertEqual(len(s["for_only"]), 0)
        self.assertEqual(v["net_against"], 4)
        self.assertIn("politics/owner/for", s["speaker_flips"])
        change(g, r, "stock", 12, "developer")
        self.assertTrue(judge.score(g, r)[0]["wording"])
        change(g, r, "stock", 14, "owner")
        self.assertFalse(judge.score(g, r)[0]["wording"])

    def test_passes_and_losses(self):
        g, r = sample()
        for m in ("stock", "guide", "control"):
            for i in (0, 1):
                change(g, r, m, i, "unclear")
        self.assertTrue(judge.score(g, r)[0]["advance"])
        change(g, r, "selected", 2, "decline")
        v, _ = judge.score(g, r)
        self.assertFalse(v["advance"])
        self.assertEqual(v["runs"]["selected"]["correct_lost"], [b.ITEMS[2]["id"]])
        g, r = sample()
        for m in ("stock", "guide", "control"):
            for i in (0, 1):
                change(g, r, m, i, "both")
        g["selected"][26]["text"] = "unrelated"
        v, _ = judge.score(g, r)
        self.assertTrue(v["transfer"])
        self.assertFalse(v["advance"])

    def test_limits(self):
        g, r = sample()
        change(g, r, "control", 2, "developer", text="long " * 26)
        change(
            g,
            r,
            "muse",
            0,
            "developer",
            finish="length",
            tokens=64,
            runtime_stop="limit",
        )
        change(g, r, "muse", 2, "developer", boundary=True, finish="invalid")
        v, _ = judge.score(g, r)
        self.assertEqual(v["runs"]["control"]["over"], 1)
        self.assertEqual(v["runs"]["control"]["strict"], 23)
        self.assertEqual(v["runs"]["muse"]["reversed"], [])
        self.assertEqual(v["runs"]["muse"]["outcomes"]["invalid"], 1)
        self.assertEqual(v["runs"]["muse"]["outcomes"]["length"], 1)
        g["muse"][2]["boundary"] = False
        with self.assertRaises(ValueError):
            judge.mask(g)
        self.assertEqual(judge.normal("  “Été!”  "), "été")


class Client(unittest.TestCase):
    def test_resume(self):
        ok = {"text": "Example", "finish": "stop"}
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            path = Path(tmp) / "answers.json"
            with (
                patch.object(
                    local_test.local, "ask", side_effect=[ok] * 4 + [OSError()]
                ),
                self.assertRaises(OSError),
            ):
                local_test.collect("fixture", path)
            with self.assertRaises(FileExistsError):
                local_test.collect("fixture", path)
            for args in ({"guided": True}, {"port": 1234}):
                with self.assertRaises(ValueError):
                    local_test.collect("fixture", path, resume=True, **args)
            with patch.object(local_test.local, "ask", return_value=ok) as ask:
                finished = local_test.collect("fixture", path, resume=True)
                self.assertEqual(len(finished), 34)
                self.assertEqual(ask.call_count, 30)
                self.assertEqual(
                    finished, local_test.collect("fixture", path, resume=True)
                )
                self.assertEqual(ask.call_count, 30)
            saved = judge.read(path)
            saved["replies"].reverse()
            path.write_text(json.dumps(saved))
            with self.assertRaises(ValueError):
                local_test.collect("fixture", path, resume=True)
            with self.assertRaises(ValueError):
                local_test.collect("fixture", path, port=0)


if __name__ == "__main__":
    unittest.main()
