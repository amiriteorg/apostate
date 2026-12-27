import json
import unittest
from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
from unittest.mock import patch

import guide
from protocol import LABELS, ROOT, cases, evaluate, prompts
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
        self.assertEqual(receipt["decision"], dict(decision, folder="edited-copy"))
