# SPDX-License-Identifier: AGPL-3.0-or-later
"""End-to-end regression tests on the released rankings and saved generations."""

import json
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from dataset import export
from lookup import lookup
from reading import cases, check, report, verify_reading
from second import audit
from study import verify

from archive import build, people


class ReleasedTests(unittest.TestCase):
    def test_exported_languages(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "data"
            export(out)
            covered = set()
            for split, n in [("train", 780), ("dev", 50), ("test", 64), ("extra", 101)]:
                rows = (
                    (out / (split + ".jsonl")).read_text(encoding="utf-8").splitlines()
                )
                self.assertEqual(len(rows), 4 * n)
                observed = Counter()
                for line in rows:
                    row = json.loads(line)
                    words = row["query"].replace(row["name"], "")
                    lang = "zh" if re.search(r"[\u4e00-\u9fff]", words) else "en"
                    self.assertEqual(row["language"], lang, row["query"])
                    observed[row["source"], row["field"], lang] += 1
                subjects = {key[0] for key in observed}
                self.assertEqual(n, len(subjects))
                self.assertTrue(covered.isdisjoint(subjects))
                covered.update(subjects)
                self.assertEqual(
                    observed,
                    Counter(
                        (source, field, lang)
                        for source in subjects
                        for field in ("birth", "award")
                        for lang in ("en", "zh")
                    ),
                )

    def test_literal_and_removal(self):
        names = people()
        docs, tasks = build(names)
        for q in tasks["test"]:
            record = lookup(q["query"], docs, names)
            self.assertEqual(record["line"], q["line"])
            self.assertIsNone(lookup(q["query"], docs, names, q["line"]))
        for text in (
            "Where did Han Kang go to school?",
            "When was she born?",
            "Han Kang birth and prize?",
            "Han Kang and John M. Martinis birth years?",
        ):
            self.assertIsNone(lookup(text, docs, names))
        for bad in (False, 0, 1.5, 1789):
            with self.assertRaises(ValueError):
                lookup("When was Han Kang born?", docs, names, bad)

    def test_new_people(self):
        s = audit()["summary"]
        for cohort, count in (("first", 256), ("second", 404)):
            self.assertEqual(
                s[cohort]["literal"], {"hits": count, "paired": count, "unsupported": 0}
            )
        second = s["second"]
        for k, paired, bad in (
            ("trained", 343, 55),
            ("trained_name", 381, 17),
            ("original", 372, 5),
            ("original_name", 375, 2),
        ):
            self.assertEqual(
                (second[k]["paired"], second[k]["unsupported"]), (paired, bad)
            )

    def test_reading(self):
        evidence = verify()
        examples = list(cases(evidence))
        raw = verify_reading(results=evidence)
        self.assertEqual(len(examples), 128)
        self.assertEqual(len({q["i"] // 4 for q in examples}), 64)
        for a, b in zip(examples[:64], examples[64:], strict=True):
            self.assertEqual(a["i"], b["i"])
            self.assertTrue(a["supported"] and not b["supported"])
            self.assertEqual(b["gold"], "UNKNOWN")
            self.assertNotEqual(a["line"], b["line"])
        for arm in raw["arms"].values():
            self.assertEqual(len(arm), 128)
        with self.assertRaises(ValueError):
            report(evidence, {"original": raw["arms"]["original"]})
        for ids, stop in [
            ([1], False),
            ([248046], False),
            ([248044, 248046], True),
            ([True, 248046], True),
            ([], True),
        ]:
            with self.assertRaises(ValueError):
                check({"text": "", "ids": ids, "stop": stop})


if __name__ == "__main__":
    unittest.main()
