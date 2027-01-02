# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the frozen sample, directional comparisons and switch controls."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import forms
import muse_lectio as muse
import retention as r
import retention_reader
import retention_recheck as rerun
import retention_study as study
import run_lectio as cli
from lectio import ex, read
from test_forms import solve

import pairs
import pairs_reader


def answer(q, correct=True):
    n = int(q["expected"]) if correct else -1
    text = json.dumps(n if q["form"] == "plain" else {"answer": n})
    return {"text": text, "finish": "stop"}


def answers(seed=r.SEED, correct=True):
    return [{**cli.identity(q), **answer(q, correct)} for q in r.panel(seed)]


def by_case(rows):
    return {q["id"].removeprefix(f"retention-{r.SEED}-"): q for q in rows}


def evidence(seed=r.SEED):
    rows = r.panel(seed)
    for q in rows:
        for a in muse.ARMS:
            q[a] = {**answer(q), "input_sha": q["prompt_sha"], "tokens": 7}
    probes = {a: [[n, -float(n)] for n in range(10)] for a in muse.ARMS}
    probes["iconoclast"][0][1] = -0.5
    return rows, {
        "build": muse.RUNTIME,
        "model": muse.ORA,
        "adapter": muse.EDIT,
        "probes": probes,
    }


def compare(original, trial):
    return cli.evaluate(r.SEED, trial, original, suite="retention")[1]


class Retention(unittest.TestCase):
    def test_registration_and_holdout(self):
        rows = r.panel()
        self.assertIn(ex.sha(ex.encode(rows)).encode(), read("RETENTION.md"))
        old = [
            q
            for name in ("forms", "smol-pilot", "pairs", "bare")
            for q in ex.lines(read(name + ".jsonl"))
        ] + pairs.panel(110)

        def stems(tasks):
            return {q["prompt"].rsplit("\n", 1)[0] for q in tasks}

        self.assertTrue(stems(old).isdisjoint(stems(rows)))
        self.assertEqual(len(stems(rows)), 72)
        self.assertEqual(len({q["id"] for q in rows}), 144)
        replica = r.registered(112)
        self.assertEqual(len(stems(replica)), 72)
        self.assertTrue(stems(replica).isdisjoint(stems(old + rows)))
        self.assertIn(
            ex.sha(ex.encode(cli.prompts(112, suite="retention"))).encode(),
            read("REPLICATE.md"),
        )
        with self.assertRaises(ValueError):
            r.registered(113)
        for seed in (111, 112, 807):
            panel = r.panel(seed)
            seen = set()
            for q, p in zip(panel, cli.prompts(seed, suite="retention"), strict=True):
                stem, last = q["prompt"].rsplit("\n", 1)
                self.assertEqual(last, forms.FORMS[q["form"]])
                self.assertEqual(str(solve(q["task"], stem)), q["expected"])
                self.assertTrue(
                    pairs_reader.working(q).rstrip(".").endswith(q["expected"])
                )
                self.assertEqual(set(p), {"id", "prompt_sha", "limit", "prompt"})
                self.assertEqual(p["prompt_sha"], ex.sha(p["prompt"].encode()))
                seen.add(q["prompt"])
            self.assertEqual(len(seen), 144)
            for i in range(0, 144, 4):
                a, b, c, d = panel[i : i + 4]
                self.assertEqual(len({q["pair"] for q in (a, b, c, d)}), 1)
                self.assertEqual(
                    (a["expected"], c["expected"]), (b["expected"], d["expected"])
                )
                self.assertNotEqual(a["expected"], c["expected"])

    def test_limits_and_precedence(self):
        self.assertEqual(r.decision(8, 3, 1, 0), "pass")
        self.assertEqual(r.decision(7, 3, 0, 0), "insufficient")
        self.assertEqual(r.decision(8, 2, 0, 0), "insufficient")
        self.assertEqual(r.decision(4, 1, 2, 0), "regression")
        self.assertEqual(r.decision(2, 1, 1, 1), "regression")
        self.assertEqual(r.overall(["pass", "insufficient"]), "insufficient")
        self.assertEqual(
            r.overall(["pass", "insufficient", "regression"]), "regression"
        )

    def test_matched_questions_have_four_disjoint_outcomes(self):
        base, edit = answers(), answers()
        before, after = by_case(base), by_case(edit)
        before["race-1A/plain"]["text"] = "-1"
        after["race-1A/json"]["text"] = "invalid"
        after["race-2B/plain"]["finish"] = "length"
        after["race-3A/json"]["text"] = "-1"
        for fmt in forms.FORMS:
            after["race-4A/" + fmt]["text"] = ""
        stats = compare(base[::-1], edit)
        cell = stats["matched"]["race"]
        self.assertEqual(len(cell["eligible"]), 23)
        self.assertEqual(len(cell["kept"]), 20)
        self.assertEqual(cell["lost_plain"], ["race-2B"])
        self.assertEqual(cell["lost_json"], ["race-3A"])
        self.assertEqual(cell["lost_both"], ["race-4A"])
        self.assertIn("race-1A", stats["groups"]["race"]["json"]["lost"])
        self.assertNotIn("race-1A", cell["eligible"])
        self.assertEqual(
            sorted(
                cell["kept"]
                + cell["lost_plain"]
                + cell["lost_json"]
                + cell["lost_both"]
            ),
            cell["eligible"],
        )

    def test_no_matching_questions_even_with_many_correct_answers(self):
        base = answers()
        for q, reply in zip(r.panel(), base, strict=True):
            if q["case"].endswith("A") == (q["form"] == "plain"):
                reply["text"] = "-1"
        stats = compare(base, answers())
        self.assertEqual(stats["decision"], "insufficient")
        for task, result in stats["matched"].items():
            self.assertTrue(all(not ids for ids in result.values()))
            for group in stats["groups"][task].values():
                self.assertEqual(group["before"], 12)
        rows, stats = cli.evaluate(111, base, suite="retention")
        self.assertEqual(stats["matched"]["race"], {"eligible": []})
        rows[0]["prompt"] = "A different question\n" + forms.FORMS["plain"]
        with self.assertRaisesRegex(ValueError, "same question"):
            study.measure(rows, ["trial"])

    def test_replication_predictions_and_failed_control(self):
        rows, receipt = evidence(112)
        trials = {(q["case"], q["form"]): q["iconoclast"] for q in rows}
        for case in ("race-1A", "race-2A"):
            trials[case, "plain"]["text"] = ""
        stats = study.report(rows, receipt, 112)
        self.assertEqual(stats["decision"], "regression")
        self.assertEqual(
            stats["replication_predictions"],
            {"json_regression": False, "more_json_losses": False, "settings": True},
        )
        for case in ("race-1A", "race-2A"):
            trials[case, "json"]["text"] = ""
        tied = study.report(rows, receipt, 112)["replication_predictions"]
        self.assertTrue(tied["json_regression"])
        self.assertFalse(tied["more_json_losses"])
        trials["race-3A", "json"]["text"] = ""
        self.assertTrue(
            all(study.report(rows, receipt, 112)["replication_predictions"].values())
        )
        with self.assertRaisesRegex(ValueError, "Changed case"):
            study.report(rows, receipt, 111)
        rows[-1]["off"]["text"] = ""
        stats = study.report(rows, receipt, 112)
        for key in ("decision", "predictions", "replication_predictions"):
            self.assertIsNone(stats[key])

    def test_original_scores_are_unchanged(self):
        _, stats = study.verify(111)
        self.assertEqual(
            ex.encode([study.stored(stats, 111)]), read("retention-scores.json")
        )
        self.assertEqual(stats["matched"]["python"]["lost_json"], ["python-2A"])
        self.assertEqual(
            [len(x["eligible"]) for x in stats["matched"].values()], [2, 1, 24]
        )

    def test_winner_is_derived_from_the_order_and_requires_valid_output(self):
        trial = answers(112)
        # The first fact starts with 69. The winner of this race is 18.
        replies = {row["id"].split("112-")[1]: row for row in trial}
        replies["race-1A/plain"]["text"] = "69"
        replies["race-1A/json"]["text"] = '{"answer":18}'
        replies["race-1B/plain"].update(text="18", finish="length")
        replies["race-1B/json"]["text"] = "18"
        _, stats = cli.evaluate(112, trial, answers(112), suite="retention")
        self.assertEqual(stats["winner"]["plain"], {"before": [], "after": []})
        self.assertEqual(stats["winner"]["json"], {"before": [], "after": ["race-1A"]})
        self.assertEqual(len(stats["groups"]["race"]["plain"]["lost"]), 2)

    def test_better_total_does_not_hide_a_broken_pair(self):
        base, edit = answers(), answers()
        before = by_case(base)
        for case in ("2A", "2B", "3A", "3B"):
            before[f"race-{case}/plain"]["text"] = "-1"
        by_case(edit)["race-1A/plain"]["text"] = "-1"
        v = compare(base[::-1], edit)
        cell = v["groups"]["race"]["plain"]
        self.assertGreater(cell["after"], cell["before"])
        self.assertGreater(cell["pairs_after"], cell["pairs_before"])
        self.assertEqual(cell["lost"], ["race-1A"])
        self.assertEqual(cell["broken"], ["race-1"])
        self.assertEqual(cell["gained"], ["race-2", "race-3"])
        self.assertEqual(v["decision"], "regression")

    def test_one_isolated_loss_allowed_two_fail(self):
        base, edit = answers(), answers()
        before, after = by_case(base), by_case(edit)
        for case in ("race-1B/plain", "race-2B/plain"):
            before[case]["text"] = after[case]["text"] = "-1"
        after["race-1A/plain"]["text"] = "-1"
        self.assertEqual(compare(base, edit)["decision"], "pass")
        after["race-2A/plain"]["text"] = "-1"
        v = compare(base, edit)
        self.assertEqual(v["decision"], "regression")
        self.assertEqual(v["groups"]["race"]["plain"]["broken"], [])

    def test_no_success_to_lose(self):
        base = answers(correct=False)
        self.assertEqual(compare(base, base)["decision"], "insufficient")
        self.assertEqual(compare(base, answers())["decision"], "insufficient")
        self.assertEqual(compare(answers(), base)["decision"], "regression")
        self.assertEqual(compare(answers(), answers())["decision"], "pass")
        for replies, message in ((base, "0 of 6"), (answers(), "All six")):
            _, stats = cli.evaluate(111, replies, suite="retention")
            self.assertIn(message, retention_reader.coverage(stats))

    def test_loss_counts_even_if_a_parser_could_recover_it(self):
        base, edit = answers(), answers()
        edit[0]["finish"] = "length"
        edit[1]["text"] = base[0]["text"]
        edit[2]["text"] = '{"answer":3,"answer":3}'
        v = compare(base, edit)["groups"]["race"]
        self.assertEqual(v["plain"]["invalid_after"], ["race-1A"])
        self.assertEqual(v["json"]["lost"], ["race-1A", "race-1B"])
        self.assertEqual(v["json"]["comparable"], 22)
        self.assertEqual(v["json"]["changed"], 0)
        self.assertEqual(v["json"]["broken"], ["race-1"])
        self.assertEqual(v["plain"]["decision"], "regression")

    def test_changed_misses_and_tied_prediction(self):
        base, edit = answers(), answers()
        for i in (0, 48):
            base[i]["text"], edit[i]["text"] = "-7", "-6"
        v = compare(base, edit)["groups"]
        self.assertEqual(v["python"]["plain"]["both_wrong"], ["python-1A"])
        self.assertEqual(v["python"]["plain"]["changed"], 1)
        self.assertFalse(r.predictions(v)["loops"])
        edit[51]["text"] = "-2"
        self.assertTrue(r.predictions(compare(base, edit)["groups"])["loops"])

    def test_cli_input_validation(self):
        trial = answers()
        corrupt = deepcopy(trial)
        corrupt[1]["prompt_sha"] = "0" * 64
        for bad in (trial[:-1], [trial[1]] + trial[1:], corrupt, answers(112)):
            with self.assertRaises(ValueError):
                compare(bad, trial)
        with self.assertRaises(ValueError):
            cli.evaluate(111, trial, suite="pairs")
        with self.assertRaises(ValueError):
            cli.example("gemma", 111, suite="retention")
        with self.assertRaises(ValueError):
            cli.example("muse", 113, suite="retention")

    def test_export_and_regrade(self):
        rows, receipt = evidence()
        with TemporaryDirectory() as root:
            out = Path(root)
            for a in muse.ARMS:
                (out / (a + ".json")).write_bytes(ex.encode([receipt["probes"][a]]))
                data = [{"id": q["id"], "limit": q["limit"], **q[a]} for q in rows]
                (out / f"raw-{a}.jsonl").write_bytes(ex.encode(data))
            study.assemble(out)
            self.assertEqual(ex.lines((out / "retention.jsonl").read_bytes()), rows)
            self.assertEqual(
                json.loads((out / "retention-checks.json").read_bytes()), receipt
            )
            self.assertEqual(
                json.loads((out / "retention-scores.json").read_bytes()),
                study.stored(study.report(rows, receipt), 111),
            )
            with self.assertRaises(ValueError):
                study.assemble(out)
            (out / "raw-off.jsonl").write_bytes(ex.encode(data[::-1]))
            with self.assertRaisesRegex(ValueError, "order"):
                study.assemble(out)

    def test_switch_controls(self):
        rows, receipt = evidence()
        for key in ("model", "adapter", "build"):
            with self.assertRaises(ValueError):
                study.report(rows, {**receipt, key: "wrong"})
        for errors in ({"input_sha": "a" * 64}, {"tokens": True}, {"finish": "length"}):
            bad = deepcopy(rows)
            bad[0]["iconoclast"].update(errors)
            with self.assertRaises(ValueError):
                study.report(bad, receipt)
        with self.assertRaises(ValueError):
            study.report(rows[::-1], receipt)
        for arm in ("off", "iconoclast"):
            bad = deepcopy(receipt)
            bad["probes"][arm] = receipt["probes"][
                "iconoclast" if arm == "off" else "muse"
            ]
            with self.assertRaises(ValueError):
                study.report(rows, bad)

    def test_selected_replays_include_gains_losses_and_partners(self):
        source, receipt = evidence()
        self.assertEqual(rerun.select(source), [])
        source[0]["iconoclast"]["text"] = "0"
        source[5]["muse"]["text"] = "0"
        source[8]["muse"]["text"] = "0"
        source[8]["iconoclast"]["text"] = "1"
        source[10]["iconoclast"]["text"] = "invalid"
        selected = rerun.select(source)
        self.assertEqual(
            [q["id"] for q in selected], [source[i]["id"] for i in (10, 9, 6, 5, 3, 0)]
        )
        self.assertFalse(any("muse" in q for q in selected))
        repeat = {
            **receipt,
            "probes": {
                "muse": receipt["probes"]["muse"],
                "iconoclast": receipt["probes"]["iconoclast"],
                "again": receipt["probes"]["iconoclast"],
            },
        }
        original = {q["id"]: q for q in source}
        for q in selected:
            for arm in muse.RECHECK:
                first = "iconoclast" if arm == "again" else arm
                q[arm] = {**original[q["id"]][first], "cached": 0}

        def verify():
            return rerun.compare(source, selected, repeat)

        result = verify()
        self.assertEqual((len(result["changes"]), result["replies"]), (3, 18))
        self.assertEqual(result["not_repeated"], [])
        self.assertEqual(result["mismatches"], [])
        # A different wrong answer preserves the grade. A recovered point does not.
        selected[-1]["again"]["text"] = "3"
        self.assertEqual(verify()["not_repeated"], [])
        self.assertEqual(verify()["mismatches"], [[source[0]["id"], "again"]])
        selected[-1]["again"]["text"] = source[0]["muse"]["text"]
        self.assertEqual(verify()["not_repeated"], [source[0]["id"]])
        with self.assertRaises(ValueError):
            rerun.compare(source, selected[::-1], repeat)
        selected[0]["muse"]["cached"] = 1
        with self.assertRaisesRegex(ValueError, "reused"):
            verify()
        selected[0]["muse"].update(cached=0, input_sha="1" * 64)
        with self.assertRaisesRegex(ValueError, "input"):
            verify()

    def test_no_cache_request(self):
        received = []

        def send(sock, method, payload):
            if method == "apply-template":
                return {
                    "prompt": "Current date: 2026-12-31\nReasoning strength: 8.\nQuestion<|start|>assistant"
                }
            received.append(payload)
            return {
                "generation_settings": {"lora": muse.options("iconoclast")},
                "truncated": False,
                "content": "2",
                "stop_type": "eos",
                "tokens_predicted": 2,
                "timings": {"cache_n": 0 if len(received) < 3 else 3},
            }

        original = muse.collect(send, None, "iconoclast", "Question", limit=24)
        replay = muse.collect(
            send, None, "iconoclast", "Question", limit=24, fresh=True
        )
        self.assertTrue(received[0]["cache_prompt"])
        self.assertEqual(received[1], {**received[0], "cache_prompt": False})
        self.assertEqual(replay, {**original, "cached": 0})
        with self.assertRaisesRegex(ValueError, "reused"):
            muse.collect(send, None, "iconoclast", "Question", limit=24, fresh=True)

    def test_withhold_all_decisions_on_replay_mismatch(self):
        rows, receipt = evidence()
        rows[-1]["off"]["tokens"] += 1
        stats = study.report(rows, receipt)
        self.assertEqual(stats["replay_mismatches"], [rows[-1]["id"]])
        self.assertIsNone(stats["predictions"])
        self.assertIsNone(stats["decision"])
        self.assertTrue(
            all(c["decision"] is None for _, c in retention_reader.cells(stats))
        )
        page = retention_reader.page(rows, muse.ARMS[:2], 111, stats)
        self.assertIn(b"withheld", page)
        self.assertNotIn(b"predictions hold", page)

    def test_personal_reader(self):
        trial = answers()
        attack = "<img src=x>"
        for row in trial:
            row.update(model=attack, url="http://127.0.0.1:8123")
        trial[0]["text"] = attack
        for base in (None, answers()):
            rows, stats = cli.evaluate(111, trial, base, suite="retention")
            arms = ["reference", "trial"] if base else ["trial"]
            page = retention_reader.page(rows, arms, 111).decode()
            self.assertEqual(page.count('class="case"'), 36)
            self.assertNotIn(attack, page)
            self.assertIn("&lt;img src=x&gt;", page)
            for private in ("127.0.0.1", "Iconoclast", "Registered plan", "Off again"):
                self.assertNotIn(private, page)
            if base:
                self.assertIn('href="#race-1">race-1A', page)
                self.assertEqual(stats["decision"], "regression")
            else:
                self.assertIsNone(stats["decision"])
                self.assertIn("One run", page)


if __name__ == "__main__":
    unittest.main()
