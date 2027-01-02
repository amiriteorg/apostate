# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline tests. Generated examples are used only inside these tests."""

import argparse
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lectio as l
import run_lectio as cli
import score_lectio as sc
import show_lectio
import verify_lectio as verify
from lectio import ex, job


def example_batches():
    """Put perfect answers in the unobserved slots to test replay and tampering."""
    ref, qs, ids, refs = l.fixed()
    pieces = {str(k): d for k, d in zip(ref["digits"], ex.DIGITS, strict=True)}
    batches = {}
    for key in l.ORDER:
        if key in refs:
            batches[key] = copy.deepcopy(refs[key])
            continue
        label = l.label(key)
        rows = batches[key] = []
        for q, pos in zip(
            qs[label], job.fingerprint(qs[label], ids[label]), strict=True
        ):
            text = q["expected"]
            tokens = [ref["digits"][int(v)] for v in text] + [ref["model"]["stops"][0]]
            rows.append(
                {
                    "id": q["id"],
                    "prompt_sha": q["prompt_sha"],
                    **pos,
                    "ids": tokens,
                    "finish": "stop",
                    "text": text,
                    "top": tokens[0],
                    "digits": [float(d == text[0]) for d in ex.DIGITS],
                    "log_z": 4.0,
                }
            )
    return batches, pieces


def answers(seed):
    return [
        {
            "id": cli.code(q),
            "prompt_sha": q["prompt_sha"],
            "text": q["expected"],
            "finish": "stop",
        }
        for q in cli.questions(seed)
    ]


class Panel(unittest.TestCase):
    def test_solve_printed_questions(self):
        for seed in (*range(25), *l.SEEDS, 101, 2**32 - 1):
            panel = cli.local_panel(seed)
            sc.audit(panel)
            unique = {q["prompt"] for group in panel.values() for q in group}
            self.assertEqual(len(unique), 60)
            for u, t in zip(panel["units"], panel["last"], strict=True):
                self.assertEqual(u["prompt"].replace("units", "last"), t["prompt"])
                self.assertEqual(u["expected"], t["expected"])
        for bad in (-1, True, "1", 2**32):
            with self.assertRaises(ValueError):
                cli.local_panel(bad)

    def test_out_of_range_preserves_both_digits(self):
        self.assertEqual(cli.local_panel(101), l.panel(101))
        for seed in (1, 11):
            panel = cli.local_panel(seed)
            old = ex.panel(seed)[:20]
            for q, r in zip(panel["whole"], old, strict=True):
                self.assertEqual(len(q["amount"]), 2)
                self.assertEqual(q["amount"][-1], r["expected"])
                self.assertEqual(
                    q["prompt"].splitlines()[0].split()[3:],
                    r["prompt"].splitlines()[0].split()[3:],
                )

    def test_fresh_set(self):
        known = [q["prompt"] for s in l.SEEDS for q in cli.prompts(s)]
        self.assertEqual(len(set(known)), 120)
        self.assertTrue(set(known).isdisjoint(q["prompt"] for q in cli.prompts(101)))
        self.assertTrue(
            all(set(q) == {"id", "prompt", "prompt_sha"} for q in cli.prompts(101))
        )

    def test_schedule(self):
        _, qs, ids, refs = l.fixed()
        all_keys = {f"{s}-{a}-{k}" for s in l.SEEDS for a in l.ARMS for k in l.READINGS}
        self.assertEqual(set(l.ORDER) | set(refs), all_keys)
        self.assertEqual(set(l.ORDER) & set(refs), set(l.REPLAYS))
        self.assertEqual(sum(map(len, refs.values())), 100)
        bad = copy.deepcopy(ids)
        bad["1701-last"]["balance-0-a"][0] += 1
        with self.assertRaises(ValueError):
            l.validate_inputs(qs, bad)

    def test_strict_grades(self):
        q = {"expected": "09", "amount": "09"}
        for text, finish in [
            ("9", "stop"),
            ("٠٩", "stop"),
            ("09", "length"),
            ("09.", "stop"),
            ("0 9", "stop"),
            ("", "stop"),
        ]:
            self.assertEqual(
                sc.grade(q, {"text": text, "finish": finish}),
                {"valid": False, "right": False, "exact": False},
            )
        self.assertEqual(
            sc.grade(q, {"text": " 39\n", "finish": "stop"}),
            {"valid": True, "right": True, "exact": False},
        )
        for bad in [None, True, 9]:
            with self.assertRaises(ValueError):
                sc.grade(q, {"text": bad, "finish": "stop"})

    def test_format_diagnosis_is_per_reply(self):
        a = answers(101)
        rows, _ = cli.evaluate(101, a)
        self.assertEqual(cli.format_note(rows, "trial"), "")
        a[44]["finish"] = "length"
        a[46]["text"] = "The answer is 42."
        rows, stats = cli.evaluate(101, a)
        for key in ("whole", "exact"):
            self.assertEqual(stats[key]["trial"]["invalid"], 2)
        self.assertIn(
            "1 cut off at the token limit, 1 stopped with the wrong format.",
            cli.format_note(rows, "trial"),
        )

    def test_wrong_tens_digit(self):
        a = answers(101)
        a[40]["text"] = str((int(a[40]["text"][0]) + 1) % 10) + a[40]["text"][-1]
        _, s = cli.evaluate(101, a)
        self.assertEqual(s["whole"]["trial"]["correct"], 20)
        self.assertEqual(s["exact"]["trial"]["correct"], 19)
        self.assertEqual(s["exact"]["trial"]["pairs"], 9)

    def test_equal_totals_different_questions(self):
        a, b = answers(101), answers(101)
        for i in (0, 1, 20, 22):
            a[i]["text"] = "x"
        for i in (1, 2, 20, 23):
            b[i]["text"] = "x"
        _, v = cli.evaluate(101, b, a)
        self.assertEqual(v["units"]["net"], 0)
        self.assertEqual(v["units"]["gains"], ["101-balance-0-a"])
        self.assertEqual(v["units"]["losses"], ["101-balance-1-a"])
        self.assertEqual(v["last"]["gains"], ["101-balance-1-a"])
        self.assertEqual(v["kept_gains"], [])
        self.assertEqual(v["units"]["reference"]["pairs"], 9)
        self.assertEqual(v["units"]["trial"]["pairs"], 8)

    def test_follow_each_correction(self):
        a, b = answers(101), answers(101)
        for i in (0, 1, 2, 3, 20, 22):
            a[i]["text"] = "x"
        for i in (22, 23):
            b[i]["text"] = "x"
        rows, stats = cli.evaluate(101, b, a)
        for i, key in enumerate(("kept_gains", "both_right", "both_wrong", "reversed")):
            self.assertEqual(stats[key], [rows[i]["id"]])
        self.assertEqual(len(stats["units"]["gains"]), 4)

    def test_thresholds(self):
        rows = []
        for seed in l.SEEDS:
            for i, q in enumerate(cli.questions(seed)):
                base = i < 5 or 20 <= i < 29 or i >= 40
                edit = i < 8 or 20 <= i < 29 or i >= 42
                rows.append(
                    {
                        **q,
                        "base": {"valid": True, "right": base, "exact": base},
                        "dissent": {"valid": True, "right": edit, "exact": edit},
                    }
                )
        controls = [{"matched": True}] * 40
        self.assertTrue(all(sc.study(rows, controls)["predictions"].values()))
        rows[60 + 28]["base"]["right"] = False
        rows[60 + 58]["dissent"]["exact"] = False
        self.assertFalse(any(sc.study(rows, controls)["predictions"].values()))
        rows[60 + 58]["dissent"]["exact"] = True
        rows[40]["dissent"]["exact"] = True
        rows[58]["dissent"]["exact"] = False
        self.assertFalse(sc.study(rows, controls)["predictions"]["arithmetic"])


class Evidence(unittest.TestCase):
    def test_roundtrip(self):
        batches, pieces = example_batches()
        files, report = verify.build(batches, pieces)
        rows = ex.lines(files["results.jsonl"])
        controls = ex.lines(files["controls.jsonl"])
        self.assertEqual(len(rows), 120)
        self.assertEqual(report["matched"], 40)
        self.assertEqual(sum(r[a]["reused"] for a in l.ARMS for r in rows), 100)
        self.assertEqual(
            ex.encode([verify.restore(rows, controls)]), ex.encode([batches])
        )

    def test_replay_gate(self):
        batches, pieces = example_batches()
        batches[l.REPLAYS[-1]][0]["log_z"] += 1
        files, report = verify.build(batches, pieces)
        self.assertIsNone(report["predictions"])
        self.assertEqual(report["matched"], 39)
        self.assertEqual(ex.lines(files["controls.jsonl"])[20]["differences"], "log_z")

    def test_bad_evidence(self):
        for key, value in (
            ("slot", 44),
            ("id", "ABC"),
            ("input", "changed"),
            ("prompt_sha", "bad"),
            ("text", ""),
            ("top", 9999),
            ("digits", [float("nan")] * 10),
            ("finish", "length"),
        ):
            with self.subTest(field=key):
                batches, pieces = example_batches()
                batches[l.ORDER[1]][0][key] = value
                with self.assertRaises(ValueError):
                    verify.build(batches, pieces)

    def test_resume_rejects_bad_receipt(self):
        _, groups, ids, _ = l.fixed()
        batches, _ = example_batches()
        key = l.ORDER[1]
        with tempfile.TemporaryDirectory() as root:
            data = l.packet(key, batches[key])
            p = Path(root) / (key + ".json")
            p.write_bytes(ex.encode([data]))
            self.assertEqual(l.saved(p.parent, key, groups, ids), batches[key])
            data["rows"][3]["text"] = "different"
            p.write_bytes(ex.encode([data]))
            with self.assertRaisesRegex(ValueError, "receipt"):
                l.saved(p.parent, key, groups, ids)


class Local(unittest.TestCase):
    def test_bind_by_id(self):
        replies = answers(101)
        self.assertEqual(cli.evaluate(101, replies), cli.evaluate(101, replies[::-1]))
        self.assertEqual(cli.evaluate(101, replies)[1]["units"]["trial"]["correct"], 20)
        for bad in (
            [],
            replies[:-1],
            replies + [replies[0]],
            replies[:-1] + [replies[0]],
            answers(102),
        ):
            with self.assertRaises(ValueError):
                cli.evaluate(101, bad)
        for key, value in (
            ("prompt_sha", "0"),
            ("model", "b"),
            ("url", "x"),
            ("seed", 102),
            ("finish", "other"),
        ):
            with self.assertRaises(ValueError):
                cli.evaluate(101, [{**replies[0], key: value}, *replies[1:]])

    def test_html_is_data(self):
        replies = answers(101)
        attack = "</script><img src=x onerror=alert(1)>"
        replies[0].update(text=attack, right=True)
        rows, stats = cli.evaluate(101, replies)
        self.assertEqual(stats["units"]["trial"]["correct"], 19)
        page = show_lectio.page(rows, ["trial"]).decode()
        self.assertNotIn(attack, page)
        self.assertNotIn('id="study"', page)
        raw = json.loads(
            page.split('id="data" type="application/json">')[1].split("</script>")[0]
        )
        self.assertEqual(
            raw["samples"]["101"]["items"][0]["units"]["trial"]["text"], attack
        )

    def test_local_only(self):
        for url in (
            "https://localhost",
            "http://127.0.0.1.evil",
            "http://example.org",
            "http://abc@localhost",
            "http://127.0.0.1/?q",
        ):
            with self.assertRaises(ValueError):
                cli.trial.local(url)

    def test_interrupt_resume(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(cli.trial, "request") as request,
        ):
            a = argparse.Namespace(
                out=Path(tmp) / "run",
                url=cli.trial.URL,
                resume=False,
                model="local",
                seed=101,
            )
            ok = {"text": "2", "finish": "stop"}
            request.side_effect = [ok] * 7 + [TimeoutError()]
            with self.assertRaises(TimeoutError):
                cli.run(a)
            self.assertEqual(len(ex.lines(a.out.read_bytes())), 7)
            with self.assertRaises(FileExistsError):
                cli.run(a)
            a.resume = True
            a.model = "different"
            with self.assertRaises(ValueError):
                cli.run(a)
            a.model = "local"
            request.side_effect = [ok] * 53
            self.assertEqual(len(cli.run(a)), 60)
            self.assertEqual(len(cli.run(a)), 60)
            self.assertEqual(request.call_count, 61)
            with a.out.open("ab") as f:
                f.write(b"{")
            with self.assertRaises(ValueError):
                cli.run(a)


if __name__ == "__main__":
    unittest.main()
