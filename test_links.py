# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest
from collections import Counter

import link_study as study
import links
import names
import roster
from rerank import fingerprint, read


class Pairs(unittest.TestCase):
    def test_registration(self):
        pins = read(links.HERE / "inputs.json")
        self.assertEqual(
            fingerprint(pins),
            "ef750d6535339b9b12ead8dd751866884927af1778b0d1f079c0673e45ffbe13",
        )
        self.assertEqual(fingerprint(links.groups()), pins["sets"]["groups"])
        self.assertEqual(links.practice("plain"), names.practice())
        a, b = (links.practice(x) for x in ("listed", "alias"))
        for k in links.METHODS:
            self.assertEqual(fingerprint(links.practice(k)), pins["sets"][k])
        for (u, y), (v, z) in zip(a, b, strict=True):
            self.assertEqual(y, z)
            self.assertEqual(u.split("\nClaim: ")[0], v.split("\nClaim: ")[0])
            self.assertEqual(
                sum(m != n for m, n in zip(u.split(), v.split(), strict=True)), 1
            )
        cases = read(links.HERE / "cases.json")
        self.assertEqual(len(set(links.PEOPLE)), 24)
        self.assertEqual(len({c[0] for c in cases}), 24)
        for k in ("cases", "practice"):
            prior = read(names.HERE / (k + ".json"))
            self.assertFalse(set(links.PEOPLE) & {n for c in prior for n in c["names"]})
            self.assertFalse({c[0] for c in cases} & {c["topic"] for c in prior})
        rows = links.examples()
        self.assertEqual(len({q for v in rows.values() for q, _ in v}), 288)
        for v in rows.values():
            self.assertEqual(Counter(k for _, k in v), dict.fromkeys(names.LABELS, 8))
        for i, c in enumerate(cases):
            for j, keys in enumerate(links.PAIRS):
                pair = list(links.records(i, j, c))
                self.assertEqual(pair[0]["entries"], pair[1]["entries"])
                self.assertEqual(pair[0]["left"], pair[1]["left"])
                self.assertNotEqual(pair[0]["right"], pair[1]["right"])
                for side, r, k in zip(
                    ("first", "second"),
                    pair,
                    keys[::-1] if i // 6 % 2 else keys,
                    strict=True,
                ):
                    self.assertEqual(set(roster.exact(r).values()), {k})
                    self.assertEqual(rows[links.column(i, j, side)][i][1], k)

    def test_join(self):
        def half(side, idx):
            keys = study.subset(links.groups(), side)
            return {
                **study.identity("cpu"),
                "side": side,
                "inputs": dict.fromkeys(keys, idx),
                "runs": {k: {col: [0] * 24 for col in keys} for k in study.PHASES},
                "answers": [{"ids": [idx]}],
            }

        a, b = half("first", 1), half("second", 2)
        d = study.combine(a, b)
        self.assertEqual(list(d["inputs"]), list(links.groups()))
        for s in d["runs"].values():
            self.assertEqual(s["numbers"], [0] * 24)
            self.assertEqual(s["skills"], [1] * 24)
        for other in (
            a,
            {**b, "questions": "bad"},
            {**b, "runs": {}},
            {**b, "inputs": {}},
        ):
            with self.assertRaises(ValueError):
                study.combine(a, other)
