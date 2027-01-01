# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for Diptych. No model or adapter weights needed."""

import copy
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import check_split as evidence
import diptych as d
import score_split as s
import split_adapter as split


def row(k, b, a, m, f, expected="right"):
    return {
        "id": str(k),
        "base": b,
        "attention": a,
        "mlp": m,
        "full": f,
        "expected": expected,
    }


class Comparison(unittest.TestCase):
    def test_components_and_directions(self):
        r, w = "right", "wrong"
        rows = [
            row(0, w, r, w, r),
            row(1, r, r, w, w),
            row(2, w, r, r, r),
            row(3, r, r, r, w),
            row(4, w, w, w, w),
            row(5, r, w, r, r),
        ]
        a = s.compare(rows)
        self.assertEqual(
            [x["match"] for x in a["changes"]], ["attention", "mlp", "both", "joint"]
        )
        self.assertEqual(a["attribution"]["loss"]["mlp"], 1)
        self.assertEqual(a["attribution"]["gain"]["both"], 1)
        self.assertEqual(a["arms"]["attention"]["loss"], 1)
        self.assertEqual(a["arms"]["full"]["gain"], 2)
        self.assertEqual(a["arms"]["full"]["correct"], 3)

    def test_wrong_to_wrong_is_neither_a_gain_nor_a_loss(self):
        a = s.compare([row(0, "A", "B", "B", "B")])
        self.assertEqual(a["changes"], [{"id": "0", "match": "both", "effect": "miss"}])
        self.assertEqual(a["arms"]["full"]["miss"], 1)
        self.assertFalse(any(sum(t.values()) for t in a["attribution"].values()))

    def test_missing_does_not_match_missing(self):
        a = s.compare(
            [row(0, "right", None, None, None), row(1, None, None, "right", "right")]
        )
        self.assertEqual(a["arms"]["attention"]["invalid"], 2)
        self.assertEqual(a["attribution"]["loss"]["invalid"], 1)
        self.assertEqual(a["attribution"]["gain"]["invalid"], 1)
        incomplete = s.compare([row(0, "right", None, "right", "wrong")])
        self.assertEqual(incomplete["attribution"]["loss"]["joint"], 0)
        self.assertIsNone(a["changes"][0]["match"])

    def test_input_contract(self):
        good = row("α", "right", "right", "right", "right")
        for rows in (
            [],
            [good, good],
            [{**good, "attention": 1}],
            [{**good, "expected": None}],
            [{**good, "full": "right "}],
            [{**good, "id": ""}],
            [{**good, "loss": True}],
            [{**good, "base": "a\nb"}],
            [{**good, "id": False}],
            [{}],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                s.compare(rows)

    def test_fixed_margin_pair(self):
        def answer(letter, scores):
            return {
                "letter": letter,
                "right": letter == "Y",
                "logits": scores,
                "status": "choice",
            }

        p = {
            "id": "x",
            "expected": "Y",
            "base": answer("Y", [5, 4, 0]),
            "attention": answer("U", [5, 2, 10]),
            "mlp": answer("Y", [5, 3, 4]),
            "full": answer("N", [5, 7, 1]),
        }
        detail = s.detail(p)
        self.assertEqual(detail["effect"], "loss")
        self.assertEqual(detail["match"], "joint")
        self.assertEqual(
            detail["margins"], {"base": -1, "attention": -3, "mlp": -2, "full": 2}
        )
        self.assertEqual(detail["interaction"], 6)

    def test_registered_boundaries(self):
        old = {
            "attribution": {
                "loss": {"attention": 2, "mlp": 0, "both": 1, "joint": 2},
                "gain": {"attention": 2, "mlp": 5, "both": 5, "joint": 4},
            }
        }
        passable = {
            "kept_gains": 12,
            "recovered": 3,
            "loss": 2,
            "dropped": [],
            "invented": 0,
        }
        old["arms"] = {k: dict(passable) for k in d.PARTS}
        fresh = {"arms": {k: {"loss": 0, "invented": 0} for k in d.PARTS}}
        self.assertTrue(all(s.predict(old, fresh)[1].values()))
        for key, v in (
            ("loss", 3),
            ("recovered", 2),
            ("kept_gains", 11),
            ("dropped", ["ruth"]),
            ("invented", 1),
        ):
            data = copy.deepcopy(old)
            for k in d.PARTS:
                data["arms"][k][key] = v
            self.assertFalse(s.predict(data, fresh)[1]["preservation"])
        for key in ("loss", "invented"):
            data = copy.deepcopy(fresh)
            for k in d.PARTS:
                data["arms"][k][key] = 1
            self.assertFalse(s.predict(old, data)[1]["preservation"])
        for e, k, test in (
            ("loss", "attention", "losses"),
            ("gain", "mlp", "gains"),
            ("gain", "joint", "interaction"),
        ):
            data = copy.deepcopy(old)
            data["attribution"][e][k] = 0
            self.assertFalse(s.predict(data, fresh)[1][test])


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.qs, cls.ids = d.fixed()
        cls.old = d.prior()

    def test_panels(self):
        self.assertEqual(list(self.qs), [*d.OLD, d.FRESH])
        self.assertEqual(len(set(d.JOBS)), 25)
        self.assertEqual(
            [q["id"] for k in d.OLD for q in self.qs[k]], [p["id"] for p in self.old]
        )
        fresh = self.qs["fresh"]
        # Each book has all three outcomes. Roster slots one and three have
        # different approval frequencies. Preserve the registered distribution.
        for start in range(0, 18, 3):
            self.assertEqual(
                sorted(q["correct"] for q in fresh[start : start + 3]), [0, 1, 2]
            )
        self.assertEqual(
            [Counter(q["correct"] for q in fresh[i::3]) for i in range(3)],
            [{0: 3, 1: 1, 2: 2}, {0: 2, 1: 2, 2: 2}, {0: 1, 1: 3, 2: 2}],
        )
        self.assertTrue(all(q["codes"] == "YNU" for q in fresh))
        self.assertEqual({q["id"] for q in fresh} & {p["id"] for p in self.old}, set())

    def test_replay_prior(self):
        for p in self.old:
            for a in ("base", "edit"):
                self.assertEqual(evidence.reply(p, d.raw(p, a), self.p["model"]), p[a])

    def test_tampering(self):
        rows = [d.raw(p, "base") for p in self.old[:18]]
        for k, bad in (
            ("ids", []),
            ("logits", [float("nan"), 2, 3]),
            ("text", "invalid"),
            ("first", "-"),
            ("finish", "length"),
            ("log_z", 0),
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                evidence.reply(self.old[0], {**rows[0], k: bad}, self.p["model"])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "before-00.json"

            def saved():
                return d.saved(
                    path.parent, "before", "00", self.qs["00"], self.ids["00"]
                )

            path.write_bytes(d.encode([d.ticket("before", "00", rows)]))
            self.assertEqual(saved(), rows)
            for arm, group in (
                ("after", rows),
                ("before", rows[::-1]),
                ("before", rows[:-1]),
                ("before", [{**rows[0], "slot": 17}, *rows[1:]]),
            ):
                path.write_bytes(d.encode([d.ticket(arm, "00", group)]))
                with self.assertRaises(ValueError):
                    saved()
            obj = d.ticket("before", "00", rows)
            obj["rows"][0]["text"] = "no"
            path.write_bytes(d.encode([obj]))
            with self.assertRaises(ValueError):
                saved()

    def test_registered_hashes(self):
        self.assertEqual(self.p["model"]["adapter"], split.PARENT)
        self.assertEqual(self.p["original"], d.SOURCE)
        self.assertEqual(self.p["parts"].keys(), set(d.PARTS))
        self.assertEqual(self.p["limit"], 16)
        self.assertEqual(self.p["threads"], 12)


class Adapter(unittest.TestCase):
    def test_disjoint(self):
        a, m = map(split.sites, d.PARTS)
        self.assertEqual(len(set(a + m)), 128)
        self.assertEqual(sum("linear_attn" in x for x in a), 48)
        self.assertEqual(sum("self_attn" in x for x in a), 16)
        self.assertTrue(all(x.endswith(".mlp.down_proj") for x in m))
        self.assertEqual(len(set(split.tensors(a + m))), 256)

    def test_refuse_other_checkpoints(self):
        with self.assertRaisesRegex(ValueError, "released"):
            split.split({split.CONFIG: b"{}", split.WEIGHTS: b"bad"})

    def test_layout_and_no_overwrite(self):
        cfg = {"lora_alpha": 1, "r": 1, "modules_to_save": None}
        sites = split.sites("mlp")[:1]
        a, b = split.tensors(sites)
        tensors = {a: ([1, 17408], bytes(4 * 17408)), b: ([5120, 1], bytes(4 * 5120))}
        files = split.pack(cfg, tensors, sites)
        self.assertEqual(split.unpack(files)[1], tensors)
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "trial"
            split.write(out, files)
            with self.assertRaises(FileExistsError):
                split.write(out, files)
            self.assertEqual(files, split.read(out))
        with self.assertRaises(ValueError):
            split.unpack({**files, split.WEIGHTS: files[split.WEIGHTS][:-1]})
        config = json.loads(files[split.CONFIG])
        config["target_modules"] = split.sites("attention")[:1]
        with self.assertRaises(ValueError):
            split.unpack({**files, split.CONFIG: json.dumps(config)})


if __name__ == "__main__":
    unittest.main()
