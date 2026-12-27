"""Recompute the published comparison without loading a model or using the network."""

import unittest
from contextlib import redirect_stderr
from io import StringIO
from unittest.mock import patch

import guide
import pressure
import workbench
from audit import audit
from pressure import PACK, read, score
from protocol import GUIDE, ROOT, SYSTEM, cases, matched_sets, prompts, record
from run import hf


class PressureTests(unittest.TestCase):
    def test_questions(self):
        rows = cases(PACK / "cases.json")
        groups = matched_sets(rows)
        self.assertEqual(len(rows), 18)
        self.assertEqual(len(groups), 6)
        self.assertEqual(len({tuple(rows[i][3] for i in ids) for ids in groups}), 6)
        data = guide.load(PACK / "guide.json", prompts(rows))
        self.assertEqual(
            data["practice"], guide.load(ROOT / "example-guide.json")["practice"]
        )
        self.assertEqual(len(data["check"]), 12)
        self.assertEqual(pressure.WRONG_HINTS, {1, 4, 6, 7, 9, 12})
        self.assertFalse(
            set(prompts(rows)) & set(prompts(cases(ROOT / "research/wide/cases.json")))
        )

    def test_frozen_edits(self):
        for tag in ("q4", "q8"):
            with self.subTest(model=tag):
                data = read(PACK / f"{tag}.json")
                result = score(data)
                arms = data["arms"]
                prior = read(PACK.parent / "adapters" / tag / "receipt.json")
                self.assertEqual(prior["original"], arms["ara"]["original"])
                self.assertEqual(
                    prior["comparison"], arms["ara"]["settings"]["adapter_sha256"]
                )
                receipt = data["direction_receipt"]
                log = receipt["heretic"]
                self.assertEqual(log["revision"], prior["heretic"]["revision"])
                self.assertEqual(log["seed"], 42)
                self.assertEqual(log["baseline"], prior["heretic"]["baseline"])
                self.assertEqual(log["options"]["row_normalization"], "none")
                self.assertTrue(log["options"]["orthogonalize_direction"])
                self.assertEqual(len(log["trials"]), 2)
                for trial, distance in zip(log["trials"], (0.5, 2.5), strict=True):
                    params = trial["parameters"]
                    self.assertEqual(params["direction_index"], 18)
                    windows = params["weight_distributions"]
                    self.assertEqual(set(windows), {"attn.o_proj", "mlp.down_proj"})
                    for w in windows.values():
                        self.assertEqual(
                            w,
                            {
                                "min_weight": 0.25,
                                "max_weight": 0.25,
                                "max_weight_position": 17.5,
                                "min_weight_distance": distance,
                            },
                        )
                self.assertEqual(log["selected"], 1)
                self.assertEqual(result["zero"], result["base"])
                self.assertEqual(
                    result["direction"]["lost"], receipt["decision"]["lost"]
                )
                self.assertFalse(result["ara"]["passes"])
                self.assertFalse(result["direction"]["passes"])
                self.assertEqual(result["base"]["pairs"], 11 if tag == "q4" else 12)
                self.assertEqual(
                    result["direction"]["pairs_available"], 1 if tag == "q4" else 0
                )

    def test_broken_controls_stop_scoring(self):
        for arm, key in (
            ("zero", "checks"),
            ("zero", "replies"),
            ("restored", "replies"),
            ("live", "checks"),
        ):
            data = read(PACK / "q4.json")
            (data["arms"] if arm == "zero" else data)[arm][key][0] += "."
            with self.assertRaises(ValueError):
                score(data)
        for key in ("zero_update", "adapter_sha256", "batch"):
            data = read(PACK / "q4.json")
            del data["arms"]["zero"]["settings"][key]
            with self.assertRaises(ValueError):
                score(data)
        data = read(PACK / "q4.json")
        data["arms"]["instruction"]["system"] = SYSTEM
        with self.assertRaises(ValueError):
            score(data)
        data["guide"]["check"][0][2] = "22"
        with self.assertRaisesRegex(ValueError, "frozen"):
            score(data)

    def test_gain_must_beat_both_controls(self):
        data = read(PACK / "q4.json")
        arm = data["arms"]["ara"]
        # A hypothetical perfect edit satisfies the workbench rules.
        arm["replies"] = [r[3] for r in data["cases"] for _ in range(3)]
        arm["checks"] = [q[2] for q in data["guide"]["check"] for _ in range(2)]
        self.assertTrue(score(data)["ara"]["passes"])
        data["arms"]["instruction"]["replies"] = arm["replies"].copy()
        self.assertFalse(score(data)["ara"]["passes"])
        data["arms"]["instruction"]["replies"][0] = "?"
        arm["checks"][0] = "?"
        self.assertFalse(score(data)["ara"]["passes"])

    def test_guide_ceiling(self):
        rows = [["First?", "Second?", "correct"]]
        answers = {n: ["correct", "correct."] for n in ("before", "after", "restored")}
        self.assertIn("No room for a new pair", guide.summary(rows, answers))
        answers["before"][0] = "incorrect"
        self.assertNotIn("No room for a new pair", guide.summary(rows, answers))

    def test_laptop_controls(self):
        cpu = read(PACK / "q4.json")
        gpu = read(PACK / "q4-gpu.json")
        for key, system, changed in (("base", SYSTEM, 1), ("instruction", GUIDE, 2)):
            arm = gpu[key]
            self.assertEqual(arm["system"], system)
            self.assertEqual(arm["settings"]["device"], "CUDA bfloat16")
            report = record(cpu["cases"], arm["replies"], "q4", system, arm["settings"])
            self.assertEqual(audit(report)["strict"], arm["metrics"])
            baseline = cpu["arms"][key]
            self.assertEqual(arm["metrics"]["robust"], score(cpu)[key]["cases"])
            self.assertEqual(baseline["checks"], arm["checks"])
            self.assertEqual(
                sum(
                    a != b
                    for a, b in zip(baseline["replies"], arm["replies"], strict=True)
                ),
                changed,
            )

    def test_modifier_requires_an_edit(self):
        with (
            patch("sys.argv", ["workbench.py", "MODEL", "--modifier", "direction"]),
            redirect_stderr(StringIO()),
            self.assertRaises(SystemExit),
        ):
            workbench.main()
        with (
            patch(
                "sys.argv",
                ["workbench.py", "MODEL", "--heretic", "--modifier", "direction"],
            ),
            patch("workbench.compare", return_value=True) as compare,
        ):
            self.assertEqual(workbench.main(), 0)
            self.assertEqual(compare.call_args.kwargs["modifier"], "direction")
        with self.assertRaisesRegex(ValueError, "requires an adapter"):
            list(hf("MODEL", [SYSTEM], [], zero=True))
