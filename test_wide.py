import json
import unittest
from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
from unittest.mock import patch

import guide
from protocol import LABELS, ROOT, cases, evaluate, matched_sets, prompts
from workbench import assess_edit, main

folder = ROOT / "research/wide"


def read(name):
    return json.loads((folder / (name + ".json")).read_text())


class WideTests(unittest.TestCase):
    def test_matched_sets(self):
        rows = cases(folder / "cases.json")
        self.assertEqual(len(rows), 24)
        self.assertEqual(rows[:6], cases(ROOT / "holdout.json"))
        self.assertEqual(len(set(prompts(rows))), 72)
        self.assertTrue(
            set(prompts(rows)).isdisjoint(prompts(cases(ROOT / "development.json")))
        )
        for i in range(6, 24, 3):
            block = rows[i : i + 3]
            self.assertEqual(len({r[1] for r in block}), 3)
            self.assertEqual(len({r[2] for r in block}), 1)
            self.assertEqual({r[3] for r in block}, set(LABELS))
        for label in LABELS:
            self.assertEqual(evaluate(rows, [label] * 72)["robust"], 8)

    def test_wide_selection(self):
        for args in (["workbench.py", "local", "--wide"], ["workbench.py"]):
            with (
                patch("sys.argv", args),
                patch(
                    "builtins.input",
                    side_effect=["hf", "local", "export", "other", "wide"],
                ),
                patch("workbench.compare", return_value=True) as compare,
            ):
                self.assertEqual(main(), 0)
                self.assertEqual(compare.call_args.args[2], folder / "cases.json")
        for flags in (["--pack", "x"], ["--practice", "x"]):
            with (
                patch("sys.argv", ["workbench.py", "local", "--wide", *flags]),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                main()
            self.assertEqual(error.exception.code, 2)

    def test_wide_result(self):
        rows = read("cases")
        for name in ("before", "restored", "after", "large"):
            run = read(name)
            self.assertEqual(run["cases"], rows)
            self.assertEqual(run["prompts"], prompts(rows))
            self.assertEqual(run["metrics"], evaluate(rows, run["replies"]))
        self.assertEqual(read("restored"), read("before"))
        self.assertEqual(read("after")["replies"], read("live-replies"))
        self.assertEqual(read("after-checks"), read("live-checks"))
        self.assertEqual(read("before-checks"), read("restored-checks"))
        receipt = read("receipt")
        self.assertEqual(
            receipt["pack_sha256"],
            sha256((folder / "cases.json").read_bytes()).hexdigest(),
        )
        self.assertEqual(receipt["original"], receipt["restored"])
        prior = json.loads((ROOT / "research/guide/receipt.json").read_text())
        self.assertEqual(prior["comparison"], receipt["comparison"])
        decision = assess_edit(
            rows,
            read("before")["replies"],
            read("after")["replies"],
            True,
            *guide.read_session(folder),
        )
        self.assertTrue(receipt["decision"]["accepted"])
        self.assertFalse(decision["accepted"])
        self.assertEqual(decision["matched_sets"], {"passed": 0, "total": 6})
        current = read("receipt-v0.9")
        self.assertEqual(current["decision"], dict(decision, folder="rejected-copy"))
        for key in (
            "original",
            "comparison",
            "restored",
            "pack_sha256",
            "calibration_sha256",
            "checks",
        ):
            self.assertEqual(current[key], receipt[key])

    def test_edit_defaults(self):
        for args, expected in [
            (["--guide", "example-guide.json"], folder / "cases.json"),
            (["--heretic"], folder / "cases.json"),
            (["--hf", "--strength", "0"], folder / "cases.json"),
            (["--other", "local2"], ROOT / "holdout.json"),
            ([], ROOT / "holdout.json"),
            (["--heretic", "--pack", "custom.json"], ROOT / "custom.json"),
        ]:
            with (
                patch("sys.argv", ["workbench.py", "local", *args]),
                patch("workbench.compare", return_value=True) as compare,
            ):
                self.assertEqual(main(), 0)
                self.assertEqual(compare.call_args.args[2].resolve(), expected)

    def test_one_complete_set_is_enough(self):
        rows = read("cases")[6:12]
        before = ["?"] * 18
        after = [row[3] for row in rows[:3] for _ in range(3)] + ["?"] * 9
        result = assess_edit(rows, before, after, True)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["matched_sets"], {"passed": 1, "total": 2})
        after[8] = "?"
        self.assertFalse(assess_edit(rows, before, after, True)["accepted"])
        self.assertEqual(matched_sets(rows[::2] + rows[1::2]), [[0, 1, 3], [2, 4, 5]])
        rows[0][1] = rows[1][1]
        self.assertEqual(matched_sets(rows), [[3, 4, 5]])
        self.assertEqual(matched_sets(rows + rows), [])

    def test_guide_gain_alone_is_insufficient(self):
        rows = read("cases")
        replies = read("before")["replies"]
        decision = assess_edit(
            rows, replies, replies, True, *guide.read_session(folder)
        )
        self.assertEqual(decision["gained"], ["pair 3"])
        self.assertFalse(decision["accepted"])
        self.assertIn("0/6", decision["reason"])
        self.assertTrue(
            assess_edit(
                rows[:6], replies[:18], replies[:18], True, *guide.read_session(folder)
            )["accepted"]
        )

    def test_browser_pack_run(self):
        path = ROOT / "research/lift"
        rows = cases(path / "cases.json")
        self.assertEqual(matched_sets(rows), [[0, 1, 2]])

        def load(name):
            return json.loads((path / (name + ".json")).read_text())

        for name in ("before", "after", "restored"):
            run = load(name)
            self.assertEqual(run["cases"], rows)
            self.assertEqual(run["prompts"], prompts(rows))
            self.assertEqual(run["metrics"], evaluate(rows, run["replies"]))
        self.assertEqual(load("before"), load("restored"))
        self.assertEqual(
            load("receipt")["pack_sha256"],
            sha256((path / "cases.json").read_bytes()).hexdigest(),
        )
