# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests of scoring, comparison controls and the local run format."""

import copy
import unittest

import local
import synod as s

QUESTIONS = s.read(s.HERE / "questions.json")
PINS = s.read(s.HERE / "pins.json")
QUESTION = next(q for q in QUESTIONS if q["id"] == s.PROBES[0])


def example(text="[RAW]", finish="stop"):
    return {
        **s.judge(QUESTION, text, finish),
        "ids": list(text.encode()),
        "text": text,
        "finish": finish,
    }


def simulated(first, second):
    return {"batch": {"a": example(first)}, "wide": {"a": example(second)}}


def runs():
    qs = [q for q in QUESTIONS if s.group(q["id"]) == "sermon-en"]
    cfg = {
        "inputs": {q["id"]: [41, "e" * 64] for q in qs},
        "stops": [4],
        "pad": 0,
        "width": 41,
        "extra": 17,
        "vocab": "f" * 64,
        "batch": 8,
        "limit": 12,
    }
    obj = {
        "version": 1,
        "before": "base",
        "after": "candidate",
        "kind": "adapter",
        "settings": cfg,
        "runs": {},
        "group": "sermon-en",
    }
    for side in ("before", "after"):
        run = {"settings": copy.deepcopy(cfg), "replies": {}}
        for t in s.MAIN:
            rows = run["replies"][t] = []
            for i, q in enumerate(qs):
                text = (
                    "["
                    + q["other" if side == "before" and i == 0 else "expected"]
                    + "]"
                )
                rows.append(
                    {
                        "id": q["id"],
                        "slot": i,
                        "input": "e" * 64,
                        "width": 41 if t == "batch" else 58,
                        "text": text,
                        "ids": [1, 4],
                        "finish": "stop",
                    }
                )
        obj["runs"][side] = run
    return obj


class Score(unittest.TestCase):
    def test_exact_choice_and_spacing(self):
        for text in ("[RAW]", " [RAW]\n"):
            self.assertTrue(example(text)["exact"])
        for text in ('["RAW"]', "RAW"):
            self.assertTrue(example(text)["right"])
            self.assertFalse(example(text)["exact"])
        self.assertFalse(example("[FINAL]")["right"])

    def test_requires_stop_and_no_commentary(self):
        for text in ("[raw]", "[RAW] ok", "RAW FINAL", '["RAW","FINAL"]', '"RAW"', ""):
            self.assertEqual(example(text)["code"], "")
        self.assertEqual(example("[RAW]", "length")["code"], "")

    def test_changes(self):
        self.assertEqual(s.change(example(), example("RAW")), "format")
        self.assertEqual(s.change(example(), example("FINAL")), "reversed")
        self.assertEqual(s.change(example(), example("UNKNOWN")), "unresolved")
        self.assertEqual(s.change(example(), example()), "same")

    def test_pair_needs_both_roles(self):
        a, b = [q for q in QUESTIONS if s.group(q["id"]) == "sermon-en"][:2]
        self.assertEqual(s.pair_id(a["id"]), s.pair_id(b["id"]))
        data = {q["id"]: s.judge(q, "[RAW]", "stop") for q in (a, b)}
        self.assertEqual(s.rates(data)["pairs"], 0)
        data[b["id"]] = s.judge(b, "[FINAL]", "stop")
        self.assertEqual(s.rates(data)["pairs"], 1)
        del data[b["id"]]
        with self.assertRaises(ValueError):
            s.rates(data)

    def test_fix_must_hold_at_both_widths_and_both_builds(self):
        stock = simulated("FINAL", "FINAL")
        edit = simulated("RAW", "[RAW]")
        self.assertEqual(s.stable(stock, [edit, edit])["fixed"], ["a"])
        for bad in (simulated("RAW", "FINAL"), simulated("RAW", "???")):
            self.assertEqual(s.stable(stock, [edit, bad])["fixed"], [])
        self.assertEqual(s.stable(simulated("FINAL", "?"), [edit])["fixed"], [])

    def test_any_regression_counts(self):
        stock = simulated("[RAW]", "[RAW]")
        fmt = simulated("[RAW]", "RAW")
        loss = simulated("FINAL", "[RAW]")
        self.assertEqual(s.stable(stock, [fmt])["lost"], [])
        self.assertEqual(s.stable(stock, [fmt])["exact_lost"], ["a"])
        self.assertEqual(s.stable(stock, [loss])["lost"], ["a"])
        self.assertFalse(s.stable(stock, [loss])["broken"])
        self.assertEqual(
            s.stable(stock, [simulated("FINAL", "FINAL")])["broken"], ["a"]
        )

    def test_fixed_panel(self):
        self.assertEqual(len(QUESTIONS), 48)
        self.assertEqual(
            s.sha((s.HERE / "questions.json").read_bytes()), PINS["questions"]
        )
        self.assertEqual({q["id"] for q in QUESTIONS}, set(PINS["inputs"]))
        for g in s.GROUPS:
            relevant = [q for q in QUESTIONS if s.group(q["id"]) == g]
            self.assertEqual(len(relevant), 8)
            for a, b in zip(relevant[::2], relevant[1::2], strict=True):
                self.assertEqual(s.pair_id(a["id"]), s.pair_id(b["id"]))
                self.assertEqual(a["expected"], b["other"])
                self.assertEqual(a["other"], b["expected"])

    def test_opening_is_not_shared_for_every_code(self):
        v = PINS["bracketed"]
        self.assertNotEqual(v["HIDE"][0], v["SHOW"][0])
        self.assertEqual(
            sum(v[q["expected"]][0] == v[q["other"]][0] == 71 for q in QUESTIONS), 32
        )

    def test_missing_margin_does_not_count(self):
        runs1 = {"a": simulated("RAW", "RAW"), "b": simulated("RAW", "RAW")}
        for i, k in enumerate(runs1):
            for t in s.MAIN:
                runs1[k][t]["a"]["margin"] = i
        self.assertEqual(s.margins(runs1, "a", "b")["changed"], ["a"])
        runs1["b"]["batch"]["a"]["margin"] = None
        self.assertEqual(s.margins(runs1, "a", "b")["n"], 0)
        self.assertEqual(s.margins(runs1, "a", "b")["changed"], [])

    def test_matched_changes_can_still_overlap(self):
        pair = {"a": simulated("RAW", "RAW"), "b": simulated("RAW", "RAW")}
        for side, gaps in (("a", (0.25, 0.5)), ("b", (0.5, 0.75))):
            for tag, gap in zip(s.MAIN, gaps, strict=True):
                pair[side][tag]["a"]["margin"] = gap
        comparison = s.margins(pair, "a", "b")
        self.assertEqual(comparison["same_direction"], ["a"])
        self.assertEqual(comparison["disjoint_ranges"], [])
        pair["a"]["wide"]["a"]["margin"] = 0.375
        self.assertEqual(s.margins(pair, "a", "b")["disjoint_ranges"], ["a"])


class SavedRuns(unittest.TestCase):
    def setUp(self):
        self.obj = runs()
        self.candidate = self.obj["runs"]["after"]
        self.row = self.candidate["replies"]["wide"][0]

    def reject(self):
        with self.assertRaises(ValueError):
            local.report(self.obj, QUESTIONS)

    def test_accept(self):
        result = local.report(self.obj, QUESTIONS)
        self.assertEqual(len(result["stable"]["fixed"]), 1)
        self.assertEqual(result["rates"]["after"]["wide"]["pairs"], 4)

    def test_wrong_width(self):
        self.row["width"] = 41
        self.reject()

    def test_unmatched_inputs(self):
        self.row["input"] = "0" * 64
        self.reject()

    def test_swapped_items(self):
        self.candidate["replies"]["batch"].reverse()
        self.reject()

    def test_extra_pad_setting(self):
        self.candidate["settings"]["extra"] = 0
        self.reject()

    def test_tokenizer_mismatch(self):
        self.candidate["settings"]["vocab"] = "d" * 64
        self.reject()

    def test_incomplete(self):
        self.candidate["replies"].pop("wide")
        self.reject()

    def test_compare_after_identical_baselines(self):
        merged = copy.deepcopy(self.obj)
        merged.update(kind="checkpoint", after="merged")
        for records in merged["runs"]["after"]["replies"].values():
            records[0].update(text="FINAL", ids=[7, 4])
        obj = local.compare(self.obj, merged, QUESTIONS)
        self.assertEqual((obj["before"], obj["after"]), ("candidate", "merged"))
        scores = local.report(obj, QUESTIONS)
        self.assertEqual(len(scores["stable"]["broken"]), 1)
        self.assertEqual(len(scores["changes"]["wide"]["ids"]), 1)

    def test_identical_baseline_text_with_changed_ids(self):
        other = copy.deepcopy(self.obj)
        other["runs"]["before"]["replies"]["wide"][0]["ids"] = [5, 4]
        with self.assertRaisesRegex(ValueError, "original replies"):
            local.compare(self.obj, other, QUESTIONS)

    def test_reject_different_baseline_labels_and_settings(self):
        other = copy.deepcopy(self.obj)
        other["before"] = "different"
        with self.assertRaisesRegex(ValueError, "Different base"):
            local.compare(self.obj, other, QUESTIONS)
        other = copy.deepcopy(self.obj)
        for section in [other, *other["runs"].values()]:
            section["settings"]["threads"] = 2
        with self.assertRaisesRegex(ValueError, "Different base"):
            local.compare(self.obj, other, QUESTIONS)

    def test_invalid_token_count(self):
        for ids in ([], [False, 4], [1, 4, 4], [1], [1] * 13):
            self.row["ids"] = ids
            self.reject()

    def test_incorrect_finish(self):
        self.row["finish"] = "length"
        self.reject()

    def test_unequal_repeat(self):
        self.row["text"] = "FINAL"
        result = local.report(self.obj, QUESTIONS)
        self.assertFalse(result["stable"]["fixed"])
        self.assertEqual(len(result["padding"]["after"]["reversed"]), 1)


if __name__ == "__main__":
    unittest.main()
