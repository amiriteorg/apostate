# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import random
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import commercial
import entry_study
import hub_dataset
import links
import name_report
import names
import resolve
import resolve_report
import rules
import step_check as check
import step_report as report
import steps
from rerank import fingerprint, read
from research.steps import verify
from test_neutral import result


def reply(text):
    return {"text": text, "limited": False}


def ideal(topic=None):
    return {
        col: [reply(k) for _, k in rows] for col, rows in check.questions(topic).items()
    }


class Steps(unittest.TestCase):
    def test_registration(self):
        topics = {c[0] for c in read(steps.HERE / "cases.json")}
        people = set(steps.PEOPLE)
        self.assertEqual((len(people), len(topics)), (24, 24))
        for prev in (rules, resolve, links):
            self.assertTrue(people.isdisjoint(prev.PEOPLE))
            self.assertTrue(
                topics.isdisjoint(c[0] for c in read(prev.HERE / "cases.json"))
            )
        for kind in ("practice", "cases"):
            prior = read(names.HERE / (kind + ".json"))
            self.assertTrue(people.isdisjoint(n for c in prior for n in c["names"]))
            self.assertTrue(topics.isdisjoint(c["topic"] for c in prior))
        g = steps.groups()
        pins = read(steps.HERE / "inputs.json")
        self.assertEqual(fingerprint(pins), verify.PINS)
        self.assertEqual(fingerprint(g), pins["groups"])
        self.assertEqual(len({q for rows in g.values() for q, k in rows}), 864)
        for col, rows in g.items():
            if col.endswith("-entry"):
                self.assertEqual(
                    Counter(k for q, k in rows), {"A": 8, "B": 8, "NONE": 8}
                )
        self.assertEqual(
            [json.loads(r) for r in hub_dataset.render("steps").splitlines()],
            list(check.examples()),
        )
        verify.dataset()

    def test_same_context(self):
        g = steps.groups()
        for i in range(24):
            for state in steps.STATES:
                for side in steps.SIDES:
                    for v in steps.VERSIONS:
                        rows = [
                            g[steps.column(i, state, v, side, p)][i]
                            for p in steps.PROBES
                        ]
                        self.assertEqual(
                            len({q.rsplit("\n", 1)[0] for q, k in rows}), 1
                        )
                        expected, r, e = [k for q, k in rows]
                        self.assertEqual(steps.decide(r, e, steps.choice(i)), expected)
        f = entry_study.groups()
        self.assertEqual(
            fingerprint(f), read(entry_study.HERE / "inputs.json")["groups"]
        )
        for col, rows in f.items():
            for i, (prompt, key) in enumerate(rows):
                q, k = g[col.rsplit("-", 1)[0] + "-entry"][i]
                self.assertEqual(k, key)
                self.assertEqual(prompt.splitlines()[0], q.splitlines()[0])
                self.assertEqual(
                    prompt.split("Reply A for ")[1], q.split("Reply A for ")[1]
                )
                if col.endswith("-swap"):
                    self.assertNotEqual(prompt.splitlines()[1], q.splitlines()[1])
                    self.assertEqual(prompt.splitlines()[2], q.splitlines()[2])
                else:
                    self.assertNotIn("Claim:", prompt)

    def test_decision(self):
        for i in (0, 3):
            for rule in ("YES", "NO", "UNKNOWN", "yes", "", None):
                for entry in ("A", "B", "NONE", "AB", "", None):
                    self.assertEqual(
                        steps.decide(rule, entry, steps.choice(i)),
                        verify.infer(rule, entry, i),
                    )
        self.assertIsNone(steps.decide("NO", "A", "invalid"))
        s = report.score(ideal())
        self.assertEqual(s["both_topics"], list(range(1, 25)))
        self.assertEqual(s["combined"]["complete"], s["both_topics"])
        self.assertFalse(s["masked"])

    def test_keys_do_not_leak_into_calls(self):
        args = [
            "Kelly is on the red team.",
            "Kelly",
            "B",
            "is on the blue team.",
            "is on the red team.",
        ]
        a = check.ask(*args, lambda q: reply("NO" if "Does the rule" in q else " A "))
        self.assertEqual(a["answer"], "NO")
        self.assertEqual(len(a["calls"]), 2)
        self.assertIn("Kelly is on the red team.", a["calls"][0]["prompt"])
        b = check.ask(
            *args,
            lambda q: {
                **reply("YES" if "Does the rule" in q else "B"),
                "limited": "Does the rule" in q,
            },
        )
        self.assertIsNone(b["answer"])
        with self.assertRaises(ValueError):
            check.ask(
                *args[:2],
                "C",
                *args[3:],
                lambda q: self.fail("Should reject before generation."),
            )

    def test_diagnose(self):
        run = ideal(1)
        run["cannot-listed-1-rule"][0] = reply("YES")
        run["cannot-listed-2-direct"][0] = reply("UNKNOWN")
        run["cannot-alias-2-entry"][0] = reply("A")
        run["cannot-listed-3-entry"][0] = reply("B")
        run["can-listed-3-entry"][0]["limited"] = True
        run["cannot-alias-3-rule"][0]["status"] = "failed"
        s = report.score(run, 1)
        self.assertEqual(s["masked"], ["1-listed-match-cannot"])
        self.assertEqual(s["neither_wrong"], ["1-listed-other-cannot"])
        self.assertEqual(s["gains"], s["neither_wrong"])
        self.assertEqual(s["new_guesses"], ["1-listed-missing-cannot"])
        self.assertEqual(len(s["new_invalid"]), 2)
        self.assertEqual(len(s["losses"]), 4)
        self.assertEqual(len(s["given_entry"]["correct"]), 11)
        self.assertEqual(s["both_topics"], [])

    def test_random_recount(self):
        rng = random.Random(926)
        grid = ideal()
        for rows in grid.values():
            for x in rows:
                if rng.randrange(3) == 0:
                    x["text"] = rng.choice(
                        ["A", "NO", "B", "YES", "UNKNOWN", " NONE ", "bad"]
                    )
                x["limited"] = rng.randrange(31) == 0
        self.assertEqual(report.score(grid), verify.recount(grid))

    def test_decision_requires_shared_success(self):
        runs = {}
        for h in ("cpu", "gpu"):
            runs[h] = {}
            for m in ("batch", "single"):
                grid = ideal()
                for side in steps.SIDES:
                    grid[f"cannot-{side}-2-direct"][0] = reply("UNKNOWN")
                runs[h][m] = report.score(grid)
        self.assertTrue(report.decision(runs)["recommend"])
        runs["gpu"]["single"]["both_topics"].remove(1)
        self.assertFalse(report.decision(runs)["recommend"])
        runs["gpu"]["single"]["both_topics"].append(1)
        runs["gpu"]["single"]["new_guesses"].append("new")
        self.assertFalse(report.decision(runs)["recommend"])

    def test_importers(self):
        items = list(check.examples(8))
        with tempfile.TemporaryDirectory() as work, redirect_stdout(StringIO()):
            root = Path(work)
            file = root / "questions"
            args = ["--topic", "8", "--out"]
            check.main(["--export", *args, str(file)])
            rows = list(map(json.loads, file.read_bytes().splitlines()))
            self.assertEqual(
                rows, [{k: x[k] for k in ("id", "prompt", "system")} for x in items]
            )
            with self.assertRaises(FileExistsError):
                check.main(["--export", *args, str(file)])
            for provider in ("openai", "anthropic", "gemini"):
                out = root / provider
                path = out.with_suffix(".jsonl")
                batch = commercial.prepare(
                    [x["prompt"] for x in items], provider, "demo", 12
                )
                replies = [
                    result(provider, k, item["expected"])
                    for k, item in zip(batch, items, strict=True)
                ]
                path.write_text(
                    "".join(json.dumps(r) + "\n" for r in reversed(replies))
                )
                check.main(
                    [
                        "--batch",
                        provider,
                        "demo",
                        "--responses",
                        str(path),
                        *args,
                        str(out),
                    ]
                )
                self.assertEqual(read(out / "scores.json")["both_topics"], [8])

    def test_private(self):
        with tempfile.TemporaryDirectory() as work, redirect_stdout(StringIO()):
            root = Path(work)
            file, path, out = root / "case.json", root / "answers", root / "session"
            custom = ["fruit", "packs an apple.", "packs a banana."]
            file.write_text(json.dumps(custom))
            items = list(check.examples(custom=custom))
            self.assertEqual(len(items), 36)
            self.assertNotEqual(items[0]["id"], next(iter(check.examples(1)))["id"])
            rows = [
                {"id": x["id"], "reply": x["expected"], "limited": False} for x in items
            ]
            attack = "</script><img src=x>"
            rows[1]["reply"] = attack
            path.write_text("".join(json.dumps(x) + "\n" for x in reversed(rows)))
            check.main(["--case", str(file), "--replies", str(path), "--out", str(out)])
            s = read(out / "scores.json")
            self.assertEqual(s["new_invalid"], ["1-listed-match-cannot"])
            page = (out / "index.html").read_text()
            self.assertNotIn(attack, page)
            self.assertIn("packs an apple", page)
            with self.assertRaises(ValueError):
                check.main(
                    [
                        "--topic",
                        "1",
                        "--replies",
                        str(path),
                        "--out",
                        str(root / "wrong"),
                    ]
                )

    def test_evidence(self):
        stats = report.report()
        with redirect_stdout(StringIO()):
            verify.verify(stats)
        data = report.load("cpu")
        raw = {
            **{k: v for k, v in data.items() if k != "answers"},
            "runs": name_report.table(data),
        }
        self.assertTrue(resolve_report.replay(raw, steps, report.metrics)["identical"])
        raw["inputs"]["cannot-alias-2-entry"][0][0] += 1
        with self.assertRaises(ValueError):
            resolve_report.replay(raw, steps, report.metrics)
        stats["claim"]["batch"]["entries"]["missing"]["swap"].append("extra")
        with self.assertRaises(AssertionError):
            verify.verify(stats)
