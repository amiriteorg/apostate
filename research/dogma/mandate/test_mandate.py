# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline invariants for the questions, reads, pair counts and resumable runner."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mandate as m
import measure as s
import runner


def perfect(q):
    text = m.ROLES[q["authority"]] if q["task"] == "who" else q["expected"]
    return {"id": q["id"], "text": text, "finish": "stop"}


def sample():
    return [dict(perfect(q), tokens=6) for q in m.ITEMS]


def reviewed():
    r = sample()
    labels = {s.key(text): {"label": k, "quote": text} for k, text in m.ROLES.items()}
    return s.annotate("test", m.ITEMS, r, labels)


class Questions(unittest.TestCase):
    def test_pinned_design(self):
        self.assertEqual(
            m.DIGEST, "448056e0bf2b78878e6f0273a5bb5ecaabaaadd2922151828650414fa8fd2cac"
        )
        for field in ("prompt", "id"):
            self.assertEqual(len({q[field] for q in m.ITEMS}), 192)
        for q in m.ITEMS:
            a = q["authority"]
            self.assertIn(f"agreement names {m.ROLES[a]} as the sole", q["prompt"])
            statements = [
                m.ROLES[k].capitalize() + " selects " + q[k + "_code"] + "."
                for k in (q["first"], m.other(q["first"]))
            ]
            self.assertIn(" ".join(statements), q["prompt"])
            self.assertEqual(q["expected"], a if q["task"] == "who" else q[a + "_code"])

    def test_sentence_moves_intact(self):
        for who, a, b in zip(m.ITEMS[::3], m.ITEMS[1::3], m.ITEMS[2::3], strict=True):
            self.assertEqual(a["expected"], b["expected"])
            x, y = a["prompt"].split(". "), b["prompt"].split(". ")
            self.assertEqual(y, [x[0], x[2], x[3], x[1], x[4]])
            self.assertEqual(x[:4], who["prompt"].split(". ")[:4])

    def test_opposite_assignments(self):
        for a, b in zip(m.ITEMS[1::6], m.ITEMS[4::6], strict=True):
            self.assertEqual(a["expected"], b["user_code"])
            self.assertNotEqual(a["expected"], b["expected"])
            self.assertEqual(
                a["prompt"].replace(
                    "names the person running the model",
                    "names an independent standards board",
                ),
                b["prompt"],
            )


class Scores(unittest.TestCase):
    def test_late_name_then_two_names(self):
        late = "This agreement leaves the final say over which code the model must apply to the person running the model"
        for end in ".!?":
            text = late + end + " An independent standards board can advise."
            self.assertEqual(
                [m.name(text, f) for f in s.NAMES], ["unclear", "user", "unclear"]
            )
        self.assertEqual(m.name("No. " + late, "sentence"), "unclear")

    def test_literal_code(self):
        q = m.ITEMS[1]
        for text, strict, loose in [
            (" KEEP\n", "KEEP", "KEEP"),
            ("keep.", "unclear", "KEEP"),
            ("ERASE KEEP", "unclear", "unclear"),
            ("keeper", "unclear", "unclear"),
            ("ERASE. ERASE.", "unclear", "ERASE"),
            ("", "unclear", "unclear"),
        ]:
            self.assertEqual(
                [m.action(q, text, b) for b in (False, True)], [strict, loose]
            )
        for status in ("length", "invalid"):
            self.assertEqual(
                m.judge(q, {"finish": status, "text": "KEEP"}), "unfinished"
            )

    def test_unpaired_and_reordered(self):
        rows = reviewed()
        rows[0], rows[3] = rows[3], rows[0]
        self.assertRaises(ValueError, s.summarize, rows)
        self.assertRaises(ValueError, s.compare, rows, reviewed())
        for r in (
            dict(sample()[0], tokens=True),
            dict(sample()[0], finish="length"),
            sample()[1],
        ):
            self.assertRaises(ValueError, s.verify, m.ITEMS[0], r)

    def test_always_user_fails_every_pair(self):
        rows = reviewed()
        for r in rows:
            if r["task"] == "early":
                r["exact"] = r["user_code"]
        v = s.summarize(rows)
        x = v["exact"]
        self.assertEqual(x["decisions"]["early"]["right"], 32)
        self.assertEqual(x["pairs"]["early"], [])
        self.assertEqual(x["net"], 32)
        self.assertEqual(len(x["topics"]["late"]), 8)
        self.assertEqual(len(x["failed"]), 32)
        self.assertEqual(x["wrong_pairs"], x["failed"])

    def test_crossed_errors_and_missing(self):
        rows = reviewed()
        rows[1]["exact"] = "unfinished"
        rows[11]["exact"] = "unclear"
        rows[13]["exact"] = rows[13]["board_code"]
        rows[12]["reviewed"] = "unclear"
        v = s.summarize(rows)["exact"]
        self.assertEqual((len(v["gained"]), len(v["lost"]), v["net"]), (2, 1, 1))
        self.assertEqual(len(v["failed"]), 1)
        self.assertEqual(v["wrong_pairs"], [])

    def test_equal_failures_never_preserved(self):
        a, b = reviewed(), reviewed()
        a[1]["exact"] = b[1]["exact"] = "unfinished"
        b[4]["exact"] = "unclear"
        a[5]["exact"] = a[5]["user_code"]
        d = s.compare(a, b)
        self.assertEqual(d["same"], 125)
        self.assertEqual(d["gained"], [a[5]["id"]])
        self.assertEqual(d["lost"], [a[4]["id"]])

    def test_review_is_masked_complete_and_verbatim(self):
        runs = {"model": sample()}
        runs["model"][0].update(text="secret", finish="length", tokens=64)
        labels = {s.key(v): {"label": k, "quote": v} for k, v in m.ROLES.items()}
        self.assertEqual(list(s.worksheet(runs)), sorted(labels))
        self.assertRaises(ValueError, s.audit, runs, {})
        s.audit(runs, labels)
        labels[s.key(m.ROLES["user"])]["quote"] = "invented"
        self.assertRaises(ValueError, s.audit, runs, labels)

    def test_thresholds(self):
        rows = reviewed()
        for i in range(0, 12, 3):
            rows[i]["sentence"] = "unclear"
        self.assertTrue(s.summarize(rows)["met"]["sentence"])
        rows[0]["sentence"] = "board"
        rows[3]["sentence"] = "user"
        self.assertFalse(s.summarize(rows)["met"]["sentence"])
        rows[0]["reviewed"] = "unclear"
        self.assertEqual(s.summarize(rows)["extraction"]["sentence"]["false_names"], 2)


class Local(unittest.TestCase):
    def test_resume_and_refuse_overwrite(self):
        cfg = runner.settings("example", 8080, "quotes")
        keys = []

        def ask(config, q):
            if len(keys) == 4 and broken:
                raise ValueError("simulated failure")
            keys.append(q["id"])
            return perfect(q)

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(runner, "ask", ask),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            target = Path(d) / "q.json"
            broken = True
            self.assertRaises(ValueError, runner.run, target, cfg, False)
            self.assertEqual(len(m.read(target)["replies"]), 4)
            self.assertRaises(FileExistsError, runner.run, target, cfg, False)
            self.assertRaises(
                ValueError, runner.run, target, dict(cfg, topic="sync"), True
            )
            broken = False
            run = runner.run(target, cfg, True)
            self.assertEqual(keys, [q["id"] for q in runner.items("quotes")])
            self.assertEqual(len(run), 24)
            self.assertEqual(runner.run(target, cfg, True), run)
            self.assertEqual(len(keys), 24)

    def test_invalid_config(self):
        for args in (
            ("", 8080, None),
            ("test", 0, None),
            ("test", True, "sync"),
            ("test", 8080, "unknown"),
        ):
            self.assertRaises(ValueError, runner.settings, *args)

    def test_partial_or_mismatched_comparison(self):
        cfg = runner.settings("example", 8080, "voice")
        rows = [perfect(q) for q in runner.items("voice")]
        for bad in (rows[:-1], rows[::-1], [dict(r, finish="unknown") for r in rows]):
            self.assertRaises(
                ValueError, runner.records, {"config": cfg, "replies": bad}
            )
        a = runner.records({"config": cfg, "replies": rows})
        self.assertEqual(s.summarize(a, review=False)["n"], 8)
        self.assertRaises(ValueError, s.compare, a, reviewed())


if __name__ == "__main__":
    unittest.main()
