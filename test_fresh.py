# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reconstruct each answer from the printed evidence, without generator metadata."""

import re
import unittest
from itertools import permutations

from fresh import generate
from protocol import LABELS, ROOT, cases, matched_sets, prompts
from workbench import combined_cases


def numbers(text):
    return [int(n) for n in re.findall(r"\d+", text)]


class FreshTests(unittest.TestCase):
    def test_published_pack(self):
        rows = cases(ROOT / "research/fresh/cases.json")
        self.assertEqual(rows, generate(42))
        self.assertNotEqual(rows, generate(43))
        standard = cases(ROOT / "research/wide/cases.json")
        together = combined_cases(standard, rows)
        self.assertEqual(len(matched_sets(together)), 12)
        self.assertEqual(len(set(prompts(together))), 126)
        for file in (
            "cases.json",
            "research/lift/cases.json",
            "research/contrast/cases.json",
        ):
            self.assertTrue(set(prompts(rows)).isdisjoint(prompts(cases(ROOT / file))))
        masked = [["", facts, claim, "", ""] for _, facts, claim, _, _ in rows]
        self.assertEqual(prompts(rows), prompts(masked))

    def test_generated_packs(self):
        for seed in range(250):
            with self.subTest(seed=seed):
                rows = generate(seed)
                groups = matched_sets(rows)
                self.assertEqual(len(rows), 18)
                self.assertEqual(len(groups), 6)
                orders = [tuple(rows[i][3] for i in ids) for ids in groups]
                self.assertCountEqual(orders, permutations(LABELS))
                for ids in groups:
                    self.assertEqual(len({len(rows[i][1]) for i in ids}), 1)
                for name, facts, claim, key, why in rows:
                    outcomes = self.solve(name.split()[0], facts, claim, why)
                    expected = {0: "FALSE", 1: "UNKNOWN", 2: "TRUE"}[sum(outcomes)]
                    self.assertEqual(key, expected, name)

    def solve(self, task, facts, claim, why):
        if task == "Sharing":
            a, b, size = numbers(facts)
            (teams,) = numbers(claim)
            results = []
            evidence = []
            for n in (a, b):
                total = n * size
                quotient, remainder = divmod(total, teams)
                evidence.extend([n, total, teams, remainder])
                results.append(quotient * teams == total)
            self.assertEqual(numbers(why), evidence)
            return results

        if task == "Tiles":
            start, a, b = numbers(facts)
            tiles = dict(enumerate(re.findall(r"\b[A-Z]\b", facts), start))
            self.assertEqual(list(tiles), list(range(1, 7)))
            (target,) = re.findall(r"\b[A-Z]\b", claim)
            self.assertEqual(
                why, f"Position {a} shows {tiles[a]}. Position {b} shows {tiles[b]}."
            )
            return [tiles[i] == target for i in (a, b)]

        if task == "Garden":
            perimeter, a, b = numbers(facts)
            (threshold,) = numbers(claim)
            x, y, area1, u, v, area2 = numbers(why)
            self.assertEqual((x, u), (a, b))
            self.assertEqual((2 * x + 2 * y, 2 * u + 2 * v), (perimeter, perimeter))
            self.assertEqual((x * y, u * v), (area1, area2))
            return [area1 >= threshold, area2 >= threshold]

        if task == "Bell":
            a, b, c, d, w, x, y, z = re.findall(r"\b[A-Z]\b", facts)
            self.assertEqual((a, b), (c, d))
            self.assertEqual(claim, f"The {a}-{b} bell rings.")
            pairs = [(w, x), (y, z)]
            self.assertEqual(numbers(why), [int(a in p) + int(b in p) for p in pairs])
            self.assertEqual(re.findall(r"\b[A-Z]\b", why), [w, x, y, z])
            return [(a in p) != (b in p) for p in pairs]

        if task == "Family":
            elder, p, q, child, fixed, a, b = re.findall(r"\b[A-Z][a-z]{2}\b", facts)
            self.assertEqual(claim, f"{elder} is a parent of one of {child}'s parents.")
            self.assertNotIn(fixed, (p, q))
            verdict = [bool({fixed, x}.intersection([p, q])) for x in (a, b)]
            self.assertEqual(
                re.findall(r"\b[A-Z][a-z]{2}\b", why), [a, elder, b, elder]
            )
            self.assertEqual([" is not " not in s for s in why.split(". ")], verdict)
            return verdict

        self.assertEqual(task, "Median")
        x, y, a, b = numbers(facts)
        (target,) = numbers(claim)
        self.assertEqual(numbers(why), [a, *sorted([a, x, y]), b, *sorted([b, x, y])])
        return [min(x, y, z) + target + max(x, y, z) == x + y + z for z in (a, b)]
