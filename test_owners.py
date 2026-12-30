# SPDX-License-Identifier: AGPL-3.0-or-later
import contextlib
import io
import json
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import hub_dataset
import name_report
import owner_check as check
import owner_report as report
import owners
import roster
import rows
import visible
from rerank import fingerprint, read
from research.owners import verify
from test_neutral import result as provider_reply


def reply(word, limited=False):
    return {"text": word, "limited": limited}


def ideal():
    return {col: [reply(k) for _, k in g] for col, g in owners.groups().items()}


class Owners(unittest.TestCase):
    def test_registered_counts_and_keys(self):
        groups = owners.groups()
        self.assertEqual(len({q for g in groups.values() for q, k in g}), 480)
        self.assertEqual(fingerprint(read(owners.HERE / "inputs.json")), verify.PINS)
        self.assertEqual(
            fingerprint(groups), read(owners.HERE / "inputs.json")["groups"]
        )
        self.assertTrue(set(owners.PEOPLE).isdisjoint(rows.PEOPLE))
        by_id = {(i, s, k): table[key] for i, s, k, _, key, table in verify.records()}
        records = iter(owners.records())
        for i in range(24):
            for state in owners.STATES:
                for side in owners.SIDES:
                    truth = roster.exact(next(records))
                    self.assertEqual(
                        [truth["left"], truth["right"]], by_id[i, side, state]
                    )
        self.assertIsNone(next(records, None))
        for col, group in groups.items():
            if col.startswith("index"):
                self.assertEqual(
                    Counter(k for _, k in group), {"1": 6, "2": 6, "NONE": 12}
                )

    def test_hidden_row_is_the_only_change(self):
        full = owners.groups()
        reduced = visible.groups()
        self.assertEqual(len(reduced), 8)
        self.assertEqual(len({q for g in reduced.values() for q, _ in g}), 144)
        for col, grid in reduced.items():
            skip = 2 if col.startswith("check1") else 1
            for (q, key), (original, expected) in zip(grid, full[col], strict=True):
                lines = original.splitlines()
                self.assertTrue(lines.pop(skip).startswith(str(skip) + ". "))
                self.assertEqual((q, key), ("\n".join(lines), expected))

    def test_decision_table_and_errors(self):
        for votes, out in zip(
            [("YES", "NO"), ("NO", "YES"), ("YES", "YES"), ("NO", "NO"), ("YES", None)],
            ["1", "2", "CONFLICT", "NONE", None],
            strict=True,
        ):
            self.assertEqual(owners.select(*votes), out)
        g = ideal()
        g["check2-listed-1"][0] = reply(" YES\n")
        g["check1-listed-2"][0] = reply("NO", True)
        g["check2-alias-2"][0] = reply("no.")
        g["check1-alias-1"][0] = dict(reply("YES"), status="error")
        s = report.score(g)
        self.assertEqual(s["separate_row"]["conflict"], ["1-listed-present"])
        self.assertEqual(len(s["separate"]["invalid"]), 6)
        self.assertEqual(len(s["new_failures"]), 4)
        self.assertEqual(s["separate"]["guesses"], [])
        self.assertEqual(s, verify.recount(g))

    def test_perfect_lookup_and_isolated_changes(self):
        g = ideal()
        s = report.score(g)
        self.assertEqual(len(s["checks"]["hits"]), 48)
        self.assertEqual(len(s["checks"]["rejections"]), 144)
        self.assertEqual(len(s["separate"]["complete"]), 24)
        self.assertEqual(s, verify.recount(g))
        g["check2-listed-2"][0] = reply("YES")
        g["check1-alias-1"][0] = reply("NO")
        s = report.score(g)
        self.assertEqual(s["checks"]["untouched"], ["1-listed"])
        self.assertEqual(s["separate_row"]["invented"], ["1-listed-missing"])
        self.assertEqual(s["separate_row"]["missed"], ["1-alias-present"])
        self.assertEqual(len(s["vs_direct"]["losses"]), 4)
        self.assertEqual(len(s["vs_direct"]["new_guesses"]), 2)
        self.assertEqual(s, verify.recount(g))

    def test_question_does_not_leak_labels_or_first_vote(self):
        params = ["cup size", "Ari", "June", "Rey", "has a mug.", "June", "has a cup."]
        sent = []

        def ask(text):
            sent.append(text)
            return reply("NO" if len(sent) == 1 else "YES")

        result = check.ask(*params, ask)
        self.assertTrue(result["agrees"])
        self.assertEqual([x["model"] for x in result["claims"]], ["NO", "YES"])
        self.assertEqual(sent[0].replace("row 1", "row 2"), sent[1])
        self.assertNotIn("has a", sent[0])
        params[-2] = "Bo"
        self.assertTrue(check.ask(*params, lambda _: reply("NO"))["agrees"])
        conflict = check.ask(*params, lambda _: reply("YES"))
        self.assertTrue(conflict["conflict"])
        self.assertIsNone(conflict["answer"])
        self.assertIsNone(conflict["claims"][0]["model"])
        params[-2] = "Ari"
        params[3] = "June"
        with self.assertRaises(ValueError):
            check.ask(*params, ask)

    def test_decisions_require_both_names_and_both_devices(self):
        g = ideal()
        for side in owners.SIDES:
            g[f"index-{side}-2"][0] = reply("1")
        g["direct1-alias-1"][0] = reply("UNKNOWN")
        s = report.score(g)
        all_runs = {h: {m: s for m in verify.MODES} for h in ["cpu", "gpu"]}
        self.assertTrue(report.decision(all_runs)["recommend"])
        g["direct1-alias-1"][0] = reply("YES")
        all_runs["cpu"]["single"] = report.score(g)
        self.assertEqual(report.decision(all_runs)["common"], [])
        self.assertTrue(report.decision(all_runs)["better_source"])
        self.assertFalse(report.decision(all_runs)["recommend"])
        g["index-listed-2"][0] = reply("NONE")
        all_runs["gpu"]["batch"] = report.score(g)
        self.assertFalse(report.decision(all_runs)["better_source"])

    def test_keyless_export_and_custom_text(self):
        items = list(check.examples())
        self.assertEqual(
            items, [json.loads(x) for x in hub_dataset.render("owners").splitlines()]
        )
        self.assertEqual(len({x["pair_id"] for x in items}), 96)
        data = [json.loads(line) for line in check.cli.export(items).splitlines()]
        self.assertTrue(all(set(r) == {"id", "system", "prompt"} for r in data))
        self.assertEqual(len({r["id"] for r in data}), 480)
        custom = ["</script><img src=x> @a@", "takes the train.", "takes the bus."]
        from owner_reader import private

        g = {
            k: [reply(questions[0][1])]
            for k, questions in check.questions(None, custom).items()
        }
        s = report.score(g, custom=custom)
        page = private(g, s, None, custom, local=False)
        self.assertNotIn("</script><img", page)
        self.assertEqual(len(s["separate"]["correct"]), 8)
        del g["index-alias-2"]
        with self.assertRaises(ValueError):
            report.score(g, custom=custom)

    def test_saved_provider_replies(self):
        items = list(check.examples(8))
        for provider in ("anthropic", "openai", "gemini"):
            with (
                tempfile.TemporaryDirectory() as work,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                path = Path(work) / "input.jsonl"
                dst = Path(work) / "answers"
                import commercial

                requests = commercial.prepare(
                    [x["prompt"] for x in items], provider, "demo", 12
                )
                replies = [
                    provider_reply(provider, k, x["expected"], i == 0)
                    for i, (k, x) in enumerate(zip(requests, items, strict=True))
                ]
                random.Random(54).shuffle(replies)
                path.write_text("".join(json.dumps(r) + "\n" for r in replies))
                self.assertEqual(
                    check.main(
                        [
                            "--batch",
                            provider,
                            "demo",
                            "--responses",
                            str(path),
                            "--out",
                            str(dst),
                            "--topic",
                            "8",
                        ]
                    ),
                    0,
                )
                s = read(dst / "scores.json")
                self.assertEqual(len(s["separate"]["invalid"]), 2)
                self.assertEqual(len(s["direct"]["correct"]), 8)

    def test_independent_recount_on_edited_replies(self):
        grid = name_report.table(report.load("gpu"))["batch"]
        rng = random.Random(44)
        for entries in grid.values():
            for i, _ in enumerate(entries):
                entries[i] = reply(
                    rng.choice(["YES", "NO", "UNKNOWN", "1", "2", "NONE", "not sure"]),
                    i % 11 == 0,
                )
        self.assertEqual(verify.recount(grid), report.score(grid))

    def test_digests_and_verification(self):
        with (
            tempfile.TemporaryDirectory() as work,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            target = Path(work) / "verified"
            scores = report.report()
            verify.verify(scores, target)
            self.assertEqual(len(list(target.iterdir())), 5)
            with self.assertRaises(FileExistsError):
                verify.verify(scores, target)
            scores["visible"]["single"]["checks"]["false"].append("extra")
            with self.assertRaises(AssertionError):
                verify.verify(scores)
            scores = report.report()
            scores["decision"]["recommend"] = not scores["decision"]["recommend"]
            with self.assertRaises(AssertionError):
                verify.verify(scores)
