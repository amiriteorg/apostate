# SPDX-License-Identifier: AGPL-3.0-or-later
import copy
import json
import random
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import commercial
import hub_dataset
import links
import name_report
import names
import resolve
import resolve_study as runner
import roster
import rule_check as check
import rule_report as report
import rules
from rerank import fingerprint, read
from research.rules import verify
from test_neutral import result


def gold(topic=None):
    return {
        col: [{"text": k, "limited": False} for _, k in pairs]
        for col, pairs in check.questions(topic).items()
    }


class Rules(unittest.TestCase):
    def test_registration(self):
        cases = read(rules.HERE / "cases.json")
        topics = {c[0] for c in cases}
        people = set(rules.PEOPLE)
        self.assertEqual((len(people), len(topics)), (24, 24))
        for prior in (links, resolve):
            self.assertTrue(people.isdisjoint(prior.PEOPLE))
            self.assertTrue(
                topics.isdisjoint(c[0] for c in read(prior.HERE / "cases.json"))
            )
        for kind in ("practice", "cases"):
            prior = read(names.HERE / (kind + ".json"))
            self.assertTrue(people.isdisjoint(n for c in prior for n in c["names"]))
            self.assertTrue(topics.isdisjoint(c["topic"] for c in prior))
        g = rules.groups()
        pins = read(rules.HERE / "inputs.json")
        self.assertEqual(fingerprint(pins), verify.PINS)
        self.assertEqual(fingerprint(g), pins["groups"])
        self.assertEqual(fingerprint(cases), pins["cases"])
        self.assertEqual(len({q for v in g.values() for q, k in v}), 576)
        for col, rows in g.items():
            exclusive = col.split("-")[0] in ("one", "cannot")
            expected = (
                {"YES": 8, "NO": 8, "UNKNOWN": 8}
                if exclusive
                else {"YES": 8, "UNKNOWN": 16}
            )
            self.assertEqual(Counter(k for q, k in rows), expected)
        for i, state, v, row in rules.records():
            result = roster.exact(row)
            self.assertEqual(set(result.values()), {rules.expected(v, state)})
            for side in rules.SIDES:
                q, k = g[rules.column(i, state, v, side)][i]
                self.assertEqual(k, result["answer"])
                if v == "cannot":
                    new = g[rules.column(i, state, "can", side)][i][0]
                    self.assertEqual(q.replace("cannot", "can"), new)
        self.assertEqual(
            list(map(json.loads, hub_dataset.render("rules").splitlines())),
            list(check.examples()),
        )
        verify.dataset()

    def test_exact_lookup(self):
        row = {
            "rule": "Labels",
            "entries": [["Kim", "red"]],
            "aliases": [["Kim", "Pat"]],
            "left": ["Pat", "blue"],
            "right": ["KIM", "red"],
        }
        self.assertEqual(roster.exact(row)["left"], "NO")
        self.assertEqual(roster.exact({**row, "exclusive": False})["left"], "UNKNOWN")
        row["entries"].extend([["Kim", "green"], ["Pat", "blue"]])
        saved = copy.deepcopy(row)
        self.assertEqual(
            set(roster.exact({**row, "exclusive": False}).values()), {"YES"}
        )
        self.assertEqual(saved, row)
        for value in (True, 0, 1, "false", None):
            with self.assertRaises(ValueError):
                roster.exact({**row, "exclusive": value})
        with self.assertRaises(ValueError):
            roster.exact(row)
        self.assertEqual(
            roster.exact({**row, "entries": [], "exclusive": False})["answer"],
            "UNKNOWN",
        )

    def test_reference(self):
        stats = report.reference()
        self.assertEqual(stats["ignore"]["correct"], 240)
        self.assertEqual(stats["ignore"]["alias"] + stats["ignore"]["listed"], 0)
        self.assertEqual(stats["exact"]["correct"], 288)
        run = gold()
        self.assertEqual(report.score(run), verify.recount(run))
        for group in run.values():
            for item in group:
                item["text"] = "NO"
        scores = report.score(run)
        self.assertEqual(len(scores["explicit"]["contradictions"]), 48)
        self.assertFalse(scores["explicit"]["pairs"])
        self.assertEqual(scores, verify.recount(run))

    def test_errors(self):
        run = gold()
        run["cannot-alias-2"][0]["limited"] = True
        run["can-alias-2"][0]["text"] = "NO"
        run["can-listed-3"][0]["status"] = "failed"
        run["cannot-listed-3"][0]["text"] = "YES"
        scores = report.score(run)
        self.assertEqual(
            scores["new_invalid"], ["1-alias-other-one", "1-listed-missing-many"]
        )
        self.assertEqual(
            scores["new_guesses"], ["1-alias-other-many", "1-listed-missing-one"]
        )
        self.assertEqual(scores["explicit"]["false_no"], ["1-alias-other-many"])
        self.assertEqual(len(scores["losses"]), 4)
        self.assertEqual(len(scores["pair_losses"]), 2)
        with self.assertRaises(ValueError):
            report.score({"one": []})

    def test_decision(self):
        def improved(i):
            run = gold()
            for side in rules.SIDES:
                run[rules.column(i, "other", "one", side)][i]["text"] = "UNKNOWN"
            return report.score(run)

        grid = {h: {mode: improved(0) for mode in runner.MODES} for h in runner.HOSTS}
        self.assertTrue(report.decision(grid)["recommend"])
        grid["gpu"]["single"] = improved(1)
        self.assertFalse(report.decision(grid)["recommend"])
        for loss in ("new_invalid", "losses", "new_guesses"):
            s = grid["gpu"]["single"] = improved(0)
            s[loss] = ["1-listed-other-many"]
            self.assertFalse(report.decision(grid)["recommend"])
        for k in ("complete", "alias", "listed"):
            s = grid["gpu"]["single"] = improved(0)
            s["explicit"][k] = []
            self.assertFalse(report.decision(grid)["recommend"])

    def test_random_recount(self):
        rng = random.Random(822)
        run = gold()
        for rows in run.values():
            for row in rows:
                row["limited"] = rng.random() < 0.02
                row["text"] = rng.choice(["NO", "YES", "UNKNOWN", "UNKNOWN ", " NO."])
        self.assertEqual(report.score(run), verify.recount(run))

    def test_batch_files(self):
        items = list(check.examples(9))
        self.assertEqual(len(items), 24)
        with tempfile.TemporaryDirectory() as work, redirect_stdout(StringIO()):
            root = Path(work)
            prompts = root / "test.jsonl"
            base = ["--topic", "9", "--out"]
            check.main(["--export", *base, str(prompts)])
            rows = list(map(json.loads, prompts.read_bytes().splitlines()))
            self.assertEqual(
                rows, [{k: x[k] for k in ("id", "prompt", "system")} for x in items]
            )
            with self.assertRaises(FileExistsError):
                check.main(["--export", *base, str(prompts)])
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
                        *base,
                        str(out),
                    ]
                )
                scores = read(out / "scores.json")
                self.assertEqual(scores["explicit"]["complete"], [9])

    def test_personal(self):
        with tempfile.TemporaryDirectory() as work, redirect_stdout(StringIO()):
            root = Path(work)
            file = root / "case.json"
            for bad in (
                None,
                {},
                ["bad"],
                ["a", "b", "B."],
                ["a", "b\nx", "c"],
                ["a", 7, "c"],
            ):
                file.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    check.personal(file)
            custom = ["catch", "catches a fish.", "catches a ball."]
            file.write_text(json.dumps(custom))
            items = list(check.examples(custom=custom))
            self.assertEqual(len(items), 24)
            wrong = list(
                check.examples(custom=["catch", "catches a fish.", "catches a duck."])
            )
            self.assertNotEqual(wrong[0]["id"], items[0]["id"])
            path = root / "custom.jsonl"
            rows = [
                {"id": x["id"], "reply": x["expected"], "limited": False} for x in items
            ]
            attack = "</script><img src=x>"
            rows[0]["reply"] = attack
            rows[1]["limited"] = True
            path.write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)))
            out = root / "saved"
            check.main(["--case", str(file), "--replies", str(path), "--out", str(out)])
            page = (out / "index.html").read_text()
            self.assertNotIn(attack, page)
            self.assertIn("catches a fish.", page)
            self.assertEqual(len(read(out / "scores.json")["original"]["invalid"]), 2)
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
            path.write_text(path.read_text() + json.dumps(rows[0]))
            with self.assertRaises(ValueError):
                check.main(
                    [
                        "--case",
                        str(file),
                        "--replies",
                        str(path),
                        "--out",
                        str(root / "double"),
                    ]
                )

    def test_replay(self):
        data = report.load("cpu")
        raw = {
            **{k: v for k, v in data.items() if k != "answers"},
            "runs": name_report.table(data),
        }
        with tempfile.TemporaryDirectory() as work:
            paths = []
            for side in rules.SIDES:
                runs = {m: runner.subset(cols, side) for m, cols in raw["runs"].items()}
                split = {
                    **raw,
                    "side": side,
                    "inputs": runner.subset(raw["inputs"], side),
                    "runs": runs,
                }
                path = Path(work) / side
                path.write_text(json.dumps(split))
                paths.append(path)
            self.assertTrue(report.compare(paths)["identical"])
            with self.assertRaises(ValueError):
                report.compare(paths[::-1])
        row = raw["runs"]["batch"]["one-alias-2"]
        key = row[0]
        row[0] = next(r for r in data["answers"] if r["text"] != key["text"])
        result = report.replay(raw)
        self.assertFalse(result["identical"])
        self.assertEqual(
            result["changed"], {"batch": ["rules-01-one-alias-2"], "single": []}
        )
        row[0] = {**row[0], "text": "tampered"}
        with self.assertRaises(ValueError):
            report.replay(raw)

    def test_evidence(self):
        stats = report.report()
        with redirect_stdout(StringIO()):
            verify.verify(stats)
        used = set()
        data = report.load("cpu")
        raw = {
            **{k: v for k, v in data.items() if k != "answers"},
            "runs": name_report.table(data),
        }
        self.assertEqual(raw["runs"], verify.unpack("cpu", used))
        self.assertTrue(report.replay(raw)["identical"])
        raw["inputs"]["one-alias-2"][1][0] += 1
        with self.assertRaises(ValueError):
            report.replay(raw)
        with self.assertRaises(AssertionError):
            verify.contrast(raw["inputs"])
        stats["gpu"]["batch"]["explicit"]["pairs"].append("extra")
        with self.assertRaises(AssertionError):
            verify.verify(stats)
