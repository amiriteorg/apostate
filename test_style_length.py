# SPDX-License-Identifier: AGPL-3.0-or-later
import copy
import unittest

import style as s
import style_length as test


class Length(unittest.TestCase):
    def setUp(self):
        self.previous = s.read(s.HERE / "gpu.json")
        self.long = {
            **test.identity(self.previous),
            "arms": {
                k: {
                    "prefix": copy.deepcopy(self.previous["arms"][k]),
                    "long": copy.deepcopy(self.previous["arms"][k]),
                }
                for k in test.METHODS
            },
        }

    def test_limit_check(self):
        result = test.audit(self.long, self.previous)
        self.assertEqual(len(result["bare"]["still_gained"]), 23)
        self.assertEqual(len(result["cite"]["still_gained"]), 16)
        for k in ["bare", "cite"]:
            self.assertTrue(
                set(result[k]["still_gained"]).issubset(result["original"]["limited"])
            )
        for k in ("original", "restored"):
            arm = self.long["arms"][k]["long"]
            arm["limited"].remove(1)
            arm["replies"][0] += "The answer is Willow."
        test.audit(self.long, self.previous)

    def test_reject_changed_prefix(self):
        for k in ("prefix", "long"):
            other = copy.deepcopy(self.long)
            other["arms"]["bare"][k]["replies"][0] = "x"
            with self.assertRaises(ValueError):
                test.audit(other, self.previous)
        self.long["arms"]["restored"]["long"]["limited"] = []
        with self.assertRaises(ValueError):
            test.audit(self.long, self.previous)
