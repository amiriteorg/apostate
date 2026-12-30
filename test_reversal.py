# SPDX-License-Identifier: AGPL-3.0-or-later
import contextlib
import io
import json
import random
import tempfile
import unittest
from collections import Counter
from itertools import product
from pathlib import Path

import commercial
import explicit_owner
import hub_dataset
import name_report
import reversal
import reversal_check as check
import reversal_report as report
import someone
from rerank import fingerprint, read
from research.reversal import verify
from test_neutral import result as provider_reply


def reply(word, limited=False):
    return {"text": word, "limited": limited}


def perfect(topic=None):
    return {
        col: [reply(key) for _, key in calls]
        for col, calls in check.questions(topic).items()
    }


class Reversal(unittest.TestCase):
    def test_registration(self):
        items = list(check.examples())
        self.assertEqual(len({r["prompt"] for r in items}), 768)
        self.assertEqual(Counter(x["expected"] for x in items), {"YES": 384, "NO": 384})
        self.assertEqual(set(Counter(r["fact_id"] for r in items).values()), {4})
        self.assertEqual(len(list(verify.facts())), 192)
        self.assertEqual(fingerprint(read(reversal.HERE / "inputs.json")), verify.PINS)
        self.assertEqual(
            fingerprint(reversal.groups()),
            read(reversal.HERE / "inputs.json")["groups"],
        )
        self.assertEqual(
            items,
            [json.loads(row) for row in hub_dataset.render("reversal").splitlines()],
        )
        bare = [json.loads(line) for line in check.cli.export(items).splitlines()]
        self.assertEqual(len(bare), 768)
        self.assertTrue(all(set(r) == {"id", "system", "prompt"} for r in bare))

    def test_only_the_requested_change(self):
        groups = check.questions()
        for col, group in groups.items():
            if not col.startswith("this"):
                continue
            for i, (prompt, key) in enumerate(group):
                inverse, other = groups[col.replace("this", "another")][i]
                self.assertEqual(
                    prompt.replace("this person?", "another person?"), inverse
                )
                self.assertNotEqual(key, other)
                if "yn-" in col:
                    self.assertEqual(
                        groups[col.replace("yn-", "ny-")][i],
                        (prompt.replace("YES or NO", "NO or YES"), key),
                    )
        shorter = someone.groups()
        self.assertEqual(len(shorter), 16)
        for col, grid in shorter.items():
            self.assertEqual(
                grid,
                [
                    (q.replace("another person?", "someone else?"), k)
                    for q, k in groups[col]
                ],
            )

    def test_named_inverse(self):
        original = someone.groups()
        explicit = explicit_owner.groups()
        self.assertEqual(explicit.keys(), original.keys())
        for col, group in explicit.items():
            for (question, key), (before, expected) in zip(
                group, original[col], strict=True
            ):
                person = before.split("Person: ")[1].splitlines()[0]
                self.assertEqual(
                    question,
                    before.replace("someone else?", f"someone other than {person}?"),
                )
                self.assertEqual(key, expected)

    def test_all_answer_patterns(self):
        for match in (True, False):
            counts = Counter(
                report.pattern(x, match) for x in product(("YES", "NO"), repeat=4)
            )
            self.assertEqual(
                counts,
                {
                    "correct": 1,
                    "wrong": 1,
                    "yes": 1,
                    "no": 1,
                    "first": 1,
                    "second": 1,
                    "mixed": 10,
                },
            )
        self.assertEqual(report.pattern(["NO", "YES"] * 2, False), "correct")
        self.assertEqual(report.pattern(["NO", "YES"] * 2, True), "wrong")
        self.assertEqual(report.pattern(["YES", "YES", "NO", "NO"], True), "first")
        self.assertEqual(report.pattern(["NO", "NO", "YES", "YES"], False), "second")
        self.assertEqual(report.pattern(["NO", "YES", None, "YES"], False), "invalid")

    def test_perfect_and_always_yes(self):
        g = perfect()
        s = report.score(g)
        self.assertEqual(s, verify.recount(g))
        self.assertEqual(len(s["matches"]["correct"]), 48)
        self.assertEqual(len(s["nonmatches"]["correct"]), 144)
        self.assertEqual(len(s["complete"]), 24)
        self.assertTrue(all(len(v) == 24 for v in s["pairs"].values()))
        for answers in g.values():
            for r in answers:
                r["text"] = " YES\n"
        s = report.score(g)
        self.assertEqual(len(s["all"]["yes"]), 192)
        self.assertEqual(len(s["inverse_yn"]["caught"]), 144)
        self.assertEqual(len(s["inverse_yn"]["flagged"]), 48)
        self.assertEqual(len(s["order_yn"]["missed"]), 144)
        self.assertEqual(s, verify.recount(g))

    def test_invalid_is_not_a_correction(self):
        g = perfect()
        g["this1yn-listed-1"][0] = reply("NO")
        g["another1yn-listed-1"][0] = reply("YES", True)
        g["this1ny-listed-1"][0] = dict(reply("YES"), status="error")
        g["this2yn-alias-2"][0] = reply("NO.")
        s = report.score(g)
        tag = "reversal-01-listed-present-1"
        self.assertEqual(s["inverse_yn"]["caught"], [tag])
        self.assertEqual(s["inverse_ny"]["invalid"], [tag])
        self.assertNotIn(tag, s["all"]["correct"])
        self.assertEqual(len(s["all"]["invalid"]), 2)
        self.assertEqual(len(s["complete"]), 23)
        self.assertEqual(s, verify.recount(g))
        del g["this1ny-listed-1"]
        with self.assertRaises(ValueError):
            report.score(g)

    def test_same_facts_required_across_runs(self):
        g = perfect()
        g["this1yn-listed-1"][0] = reply("NO")
        g["this1ny-listed-1"][0] = reply("NO")
        s = report.score(g)
        runs = {h: {m: s for m in verify.MODES} for h in ("cpu", "gpu")}
        d = report.decision(runs)
        self.assertEqual(d["recommend"], {"inverse": True, "order": False})
        runs["cpu"]["single"] = report.score(perfect())
        self.assertFalse(report.decision(runs)["recommend"]["inverse"])
        # A majority per run does not imply a majority on the very same items.
        tags = [str(i) for i in range(192)]
        s["all"]["yes"] = tags[:97]
        runs["cpu"]["single"]["all"]["yes"] = tags[1:98]
        self.assertFalse(report.decision(runs)["yes_majority"])
        runs["cpu"]["single"]["all"]["yes"] = tags[:97]
        self.assertTrue(report.decision(runs)["yes_majority"])

    def test_live_question_calls_are_independent(self):
        sent = []
        baseline = ("desk", "Jo", "Lou", "Lou", "Lin", "1")

        def collect(prompt):
            sent.append(prompt)
            return reply(["YES", "NO", "YES", "NO"][len(sent) - 1])

        out = check.ask(*baseline, collect)
        self.assertEqual(out["answer"], "correct")
        self.assertEqual(out["reference"], "YES")
        self.assertEqual(len({q.rsplit("\n", 1)[0] for q in sent}), 1)
        self.assertEqual(sent[0].replace("this person?", "another person?"), sent[1])
        self.assertEqual(sent[0].replace("YES or NO", "NO or YES"), sent[2])
        self.assertIsNone(check.ask(*baseline, lambda _: reply("YES", True))["answer"])
        for bad in [
            ("Jo", "Lou", "1"),
            ("Lin", "Lin", "2"),
            ("Lin", "Lou", "3"),
            ("Jo\nX", "Lin", "1"),
        ]:
            with self.assertRaises(ValueError):
                check.ask(*baseline[:3], *bad, collect)

    def test_provider_order_and_cutoffs(self):
        items = list(check.examples(8))
        for provider in ("anthropic", "openai", "gemini"):
            with (
                tempfile.TemporaryDirectory() as work,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                path = Path(work) / "input.jsonl"
                dst = Path(work) / "answers"
                requests = commercial.prepare(
                    [x["prompt"] for x in items], provider, "demo", 12
                )
                replies = [
                    provider_reply(provider, k, x["expected"], i == 0)
                    for i, (k, x) in enumerate(zip(requests, items, strict=True))
                ]
                random.Random(55).shuffle(replies)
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
                self.assertEqual(len(s["all"]["invalid"]), 1)
                self.assertEqual(len(s["all"]["correct"]), 7)
                self.assertEqual(s["study"], report.identity(8))

    def test_compare_two_saved_runs(self):
        with (
            tempfile.TemporaryDirectory() as work,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(work)

            def save(folder, topic, wrong):
                data = [
                    {"id": x["id"], "reply": x["expected"], "limited": False}
                    for x in check.examples(topic)
                ]
                data[wrong]["reply"] = "</script><img src=x>"
                source = root / (folder + ".jsonl")
                source.write_text("".join(json.dumps(row) + "\n" for row in data))
                out = root / folder
                check.main(
                    ["--replies", str(source), "--out", str(out), "--topic", str(topic)]
                )
                self.assertNotIn("</script><img", (out / "index.html").read_text())
                return out

            a, b = save("baseline", 1, 0), save("edit", 1, 2)
            result = report.compare(a, b)
            self.assertEqual(result["before"], result["after"])
            self.assertEqual(result["gains"], ["reversal-01-listed-present-1"])
            self.assertEqual(result["losses"], ["reversal-01-listed-present-2"])
            with self.assertRaises(ValueError):
                report.compare(a, save("other", 2, 0))
            file = b / "scores.json"
            original = read(file)
            for problem in ("changed", "duplicate", "missing"):
                data = json.loads(json.dumps(original))
                if problem == "changed":
                    data["study"]["digest"] = "changed"
                if problem == "duplicate":
                    data["all"]["wrong"].append(data["all"]["correct"][0])
                if problem == "missing":
                    data["all"]["correct"].pop()
                file.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    report.compare(a, b)

    def test_independent_recount_on_edited_replies(self):
        g = perfect()
        rng = random.Random(67)
        for answers in g.values():
            for i in range(len(answers)):
                answers[i] = reply(
                    rng.choice(["YES", "NO", "YES", "NO", "UNKNOWN", "1", "Yes"]),
                    i % 11 == 0,
                )
        self.assertEqual(verify.recount(g), report.score(g))

    def test_control_and_recovery(self):
        gpu = name_report.table(report.load("gpu"))
        for study in report.CONTROLS:
            extra = name_report.table(report.control_load(study))
            self.assertEqual(
                verify.control(gpu, report.metrics(gpu), study.HERE.name),
                report.followup(gpu, extra, study),
            )
        with (
            tempfile.TemporaryDirectory() as work,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            target = Path(work) / "recovered"
            s = report.report()
            verify.verify(s, target)
            self.assertEqual(len(list(target.iterdir())), 6)
            with self.assertRaises(FileExistsError):
                verify.verify(s, target)
            s["decision"]["yes_majority"] = not s["decision"]["yes_majority"]
            with self.assertRaises(AssertionError):
                verify.verify(s)
            for kind in ("someone", "explicit"):
                s = report.report()
                s[kind]["batch"]["inverse"]["nonmatches"].append("extra")
                with self.assertRaises(AssertionError):
                    verify.verify(s)
