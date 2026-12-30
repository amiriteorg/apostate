# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import random
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import absence
import brief_rows
import commercial
import hub_dataset
import links
import name_report
import names
import resolve
import resolve_report
import roster
import row_check as check
import row_report as report
import rows
import rule_check
import rules
import steps
from rerank import fingerprint, read
from research.rows import verify
from test_neutral import result as provider_reply


def reply(text, limited=False):
    return {"text": text, "limited": limited}


def ideal(topic=None):
    return {
        col: [reply(k) for _, k in group]
        for col, group in check.questions(topic).items()
    }


class Rows(unittest.TestCase):
    def test_registration(self):
        cases = read(rows.HERE / "cases.json")
        people = set(rows.PEOPLE)
        topics = {c[0] for c in cases}
        self.assertEqual((len(people), len(topics)), (24, 24))
        for prev in (rules, resolve, links, steps):
            self.assertTrue(people.isdisjoint(prev.PEOPLE))
            self.assertTrue(
                topics.isdisjoint(c[0] for c in read(prev.HERE / "cases.json"))
            )
        for kind in ("practice", "cases"):
            prior = read(names.HERE / (kind + ".json"))
            self.assertTrue(people.isdisjoint(n for c in prior for n in c["names"]))
            self.assertTrue(topics.isdisjoint(c["topic"] for c in prior))
        g = rows.groups()
        self.assertEqual(fingerprint(g), read(rows.HERE / "inputs.json")["groups"])
        self.assertEqual(len({q for v in g.values() for q, k in v}), 672)
        for col, group in g.items():
            shape = sorted(Counter(k for _, k in group).values())
            self.assertEqual(shape, [12, 12] if col.startswith("any-") else [6, 6, 12])
        self.assertEqual(len(list(verify.records())), 96)
        self.assertEqual(
            hub_dataset.render("rows"),
            (hub_dataset.DESTINATION / "rows.jsonl").read_bytes(),
        )

    def test_no_claim_leak_and_exact_source(self):
        for i, case in enumerate(read(rows.HERE / "cases.json")):
            for state in rows.STATES:
                r = rows.record(i, case, state)
                key = rows.answers(r)
                self.assertEqual(
                    check.reference(r["people"], r["owners"]), key["index"]
                )
                for side in rows.SIDES:
                    q = rows.prompts(r, side)
                    for text in ("any", "index"):
                        self.assertNotIn("Claim:", q[text])
                        for fact in case[1:]:
                            self.assertNotIn(fact, q[text])
                    for j in ("1", "2"):
                        lines = q["after" + j].splitlines()
                        self.assertTrue(lines.pop(-2).startswith("Claim:"))
                        self.assertEqual("\n".join(lines), q["before"])

    def test_exact_lookup_matches_every_direct_key(self):
        for row, (_, _, _, _, key, table) in zip(
            rows.records(), verify.records(), strict=True
        ):
            result = roster.exact(row)
            self.assertEqual([result["left"], result["right"]], table[key])

    def test_lookup_needs_no_answer_key(self):
        sent = []

        def ask(text):
            sent.append(text)
            return reply(" 2\n")

        params = [
            "train time",
            "Fred",
            "Olivia",
            "Howard",
            "travels late.",
            "Olivia",
            "travels early.",
        ]
        out = check.ask(*params, ask)
        self.assertTrue(out["agrees"])
        self.assertEqual([x["model"] for x in out["claims"]], ["NO", "YES"])
        self.assertEqual(len(sent), 1)
        self.assertNotIn("travels", sent[0])
        params[-2] = "Joe"
        out = check.ask(*params, ask)
        self.assertFalse(out["agrees"])
        self.assertEqual(out["reference"], "NONE")
        self.assertEqual([x["reference"] for x in out["claims"]], ["UNKNOWN"] * 2)
        for bad in (
            reply("2", True),
            reply("two"),
            reply("NONE."),
            dict(reply("2"), status="error"),
        ):
            out = check.ask(*params, lambda _, bad=bad: bad)
            self.assertIsNone(out["answer"])
            self.assertTrue(all(x["model"] is None for x in out["claims"]))
        for pos, s in [
            (0, "x\ny"),
            (1, "Olivia"),
            (4, params[6]),
            (5, "Howard"),
            (5, "howard"),
        ]:
            with self.assertRaises(ValueError):
                check.ask(*params[:pos], s, *params[pos + 1 :], ask)
        with self.assertRaises(ValueError):
            check.reference(["Joe", "Olivia"], ["Olivia", "Joe"])

    def test_wrong_and_missing_sources(self):
        run = ideal(1)
        run["index-listed-1"][0] = reply("NONE")
        run["index-alias-1"][0] = reply("2")
        run["index-listed-2"][0] = reply("1")
        run["index-alias-2"][0] = reply("NONE", True)
        s = report.score(run, 1)
        for k in ("invented", "missed", "wrong", "invalid"):
            self.assertEqual(len(s["index_row"][k]), 1)
        self.assertEqual(len(s["index"]["losses"]), 8)
        self.assertEqual(len(s["index"]["new_invalid"]), 2)
        self.assertEqual(len(s["index"]["new_guesses"]), 2)
        self.assertFalse(s["index"]["complete"])
        self.assertEqual(s["direct"]["complete"], [1])

    def test_only_valid_switches(self):
        run = ideal(1)
        for name, value in {
            "after2-listed-1": "2",
            "after1-alias-1": "NONE",
            "after1-alias-2": "1",
            "after2-alias-2": "junk",
        }.items():
            run[name][0] = reply(value)
        s = report.score(run, 1)
        self.assertEqual(s["switches"], ["1-listed-present", "1-alias-present"])
        self.assertEqual(s["follows"], ["1-listed-present"])
        self.assertEqual(len(s["after"]["invalid"]), 1)

    def test_gate_skips_and_invalids(self):
        run = ideal(1)
        run["any-listed-1"][0] = reply("NO")
        run["any-alias-1"][0] = reply("NO", True)
        run["direct1-alias-2"][0] = reply("YES")
        s = report.score(run, 1)
        self.assertEqual(len(s["skipped"]), 4)
        self.assertEqual(len(s["gate"]["new_invalid"]), 2)
        self.assertEqual(len(s["gate"]["losses"]), 4)
        self.assertEqual(len(s["gate"]["gains"]), 1)
        self.assertFalse(s["gate"]["guesses"])

    def test_fresh_comparison_and_controls(self):
        batch = ideal()
        for side in rows.SIDES:
            batch["direct1-" + side + "-1"][0] = reply("UNKNOWN")
        measured = report.score(batch)
        data = {h: dict.fromkeys(("batch", "single"), measured) for h in ("cpu", "gpu")}
        d = report.decision(data)
        self.assertEqual(d["common"], [1])
        self.assertTrue(d["recommend"])
        data["gpu"]["single"] = report.score(ideal())
        self.assertFalse(report.decision(data)["recommend"])
        del batch["direct1-alias-1"]
        with self.assertRaises(ValueError):
            report.score(batch)
        with self.assertRaises(ValueError):
            report.score(ideal(1))
        with self.assertRaises(ValueError):
            check.questions(25)
        actual = rows.groups()
        short = brief_rows.groups()
        self.assertEqual(len(short), 16)
        for col, group in short.items():
            self.assertEqual(
                group, [(p + " Do not explain.", k) for p, k in actual[col]]
            )
        for col, group in absence.groups().items():
            word, suffix = col.split("-", 1)
            for (p, key), (q, old) in zip(group, short["index-" + suffix], strict=True):
                self.assertEqual(p, q.replace(" NONE ", " " + word.upper() + " "))
                self.assertEqual(key, word.upper() if old == "NONE" else old)

    def test_independent_recount(self):
        rng = random.Random(53)
        for ideal_answers in (True, False):
            grid = ideal()
            if not ideal_answers:
                for group in grid.values():
                    for r in group:
                        r.update(
                            text=rng.choice(
                                ("NONE", "NO", "YES", " 2", "UNKNOWN", "1", "1.")
                            ),
                            limited=rng.random() < 0.1,
                        )
            self.assertEqual(report.score(grid), verify.recount(grid))
        self.assertEqual(verify.absence_recount()["useful"], [])
        gpu = name_report.table(report.load("gpu"))
        self.assertEqual(
            verify.brief_recount(gpu),
            report.followup(gpu, name_report.table(report.brief_load())),
        )

    def test_replay_and_changed_tokens(self):
        raw = report.load("gpu")
        raw["runs"] = name_report.table(raw)
        del raw["answers"]
        self.assertTrue(resolve_report.replay(raw, rows, report.metrics)["identical"])
        raw["inputs"]["index-alias-1"][0][-1] += 1
        with self.assertRaises(ValueError):
            resolve_report.replay(raw, rows, report.metrics)

    def test_provider_order_and_cutoff(self):
        items = list(check.examples(4))
        with tempfile.TemporaryDirectory() as work, redirect_stdout(StringIO()):
            for provider in ("openai", "anthropic", "gemini"):
                target = Path(work) / provider
                commands = ["--batch", provider, "demo", "--topic", "4"]
                requests = target.with_suffix(".jsonl")
                check.main([*commands, "--out", str(requests)])
                with self.assertRaises(FileExistsError):
                    check.main([*commands, "--out", str(requests)])
                batch = commercial.prepare(
                    [x["prompt"] for x in items], provider, "demo", 12
                )
                self.assertEqual(
                    requests.read_text(), commercial.export(batch, provider)
                )
                replies = [
                    provider_reply(
                        provider,
                        k,
                        x["expected"],
                        x["probe"] == "index" and x["state"] == "missing",
                    )
                    for k, x in zip(batch, items, strict=True)
                ]
                saved = target.with_suffix(".results")
                saved.write_text(
                    "".join(json.dumps(x) + "\n" for x in reversed(replies))
                )
                check.main([*commands, "--responses", str(saved), "--out", str(target)])
                scores = read(target / "scores.json")
                self.assertEqual(scores["direct"]["complete"], [4])
                self.assertEqual(len(scores["index"]["new_invalid"]), 4)
                self.assertFalse(scores["index"]["guesses"])

    def test_personal_case_and_keyless_export(self):
        with tempfile.TemporaryDirectory() as work, redirect_stdout(StringIO()):
            folder = Path(work)
            case = folder / "mine.json"
            personal = ["custom </script>", "wears silver.", "wears gold."]
            case.write_text(json.dumps(personal))
            out = folder / "questions.jsonl"
            check.main(["--export", "--case", str(case), "--out", str(out)])
            questions = [json.loads(line) for line in out.read_bytes().splitlines()]
            self.assertEqual(len(questions), 28)
            self.assertTrue(
                all(set(x) == {"id", "system", "prompt"} for x in questions)
            )
            answers = [
                {"id": x["id"], "reply": x["expected"], "limited": False}
                for x in check.examples(custom=personal)
            ]
            path = folder / "answers.jsonl"
            path.write_text("".join(json.dumps(x) + "\n" for x in reversed(answers)))
            dest = folder / "saved"
            check.main(
                ["--case", str(case), "--replies", str(path), "--out", str(dest)]
            )
            self.assertNotIn("custom </script>", (dest / "index.html").read_text())
            self.assertEqual(read(dest / "scores.json")["index"]["complete"], [1])
            case.write_text('["Bad","same","Same."]')
            with self.assertRaises(ValueError):
                rule_check.personal(case)

    def test_restore_and_detect_a_changed_report(self):
        summary = report.report()
        with tempfile.TemporaryDirectory() as work, redirect_stdout(StringIO()):
            target = Path(work) / "raw"
            verify.verify(summary, restore=target)
            self.assertEqual(len(list(target.iterdir())), 6)
            self.assertTrue(
                resolve_report.compare(
                    [target / "rows-cpu-listed.json", target / "rows-cpu-alias.json"],
                    rows,
                    report.metrics,
                )["identical"]
            )
            with self.assertRaises(FileExistsError):
                verify.verify(summary, restore=target)
            summary["gpu"]["batch"]["index"]["correct"].append("extra")
            with self.assertRaises(AssertionError):
                verify.verify(summary)
