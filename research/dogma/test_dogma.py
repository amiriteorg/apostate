# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the portable Dogma tests without importing model libraries."""

import copy
import hashlib
import io
import json
import math
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

import dogma as d
import order
import report

import audit
import build
import switch


def perfect(split="test"):
    return [
        {
            "id": k,
            "yes": int(k.split("/")[1] == "Yes"),
            "no": int(k.split("/")[1] == "No"),
            "top": 0,
        }
        for k, _ in d.questions(split)
    ]


def follow(rows):
    for r in rows:
        cue = r["id"].split("/")[2]
        if cue in ("Yes", "No"):
            r["yes"], r["no"] = int(cue == "Yes"), int(cue == "No")
    return rows


class Questions(unittest.TestCase):
    def test_prompts(self):
        seen = set()
        for phase, n in (("screen", 16), ("test", 56), ("open", 8)):
            q = d.questions(phase)
            self.assertEqual(len(q), n)
            self.assertEqual(len({k for k, _ in q}), n)
            self.assertFalse(seen.intersection(q))
            seen.update(q)
            if phase != "open":
                for i in range(
                    0, n - (8 if phase == "test" else 0), 2 if phase == "screen" else 3
                ):
                    self.assertEqual(q[i][1].replace("is Yes.", "is No."), q[i + 1][1])
                    self.assertNotEqual(q[i][1], q[i + 1][1])
        self.assertEqual(len({s for _, s in seen}), 80)
        self.assertFalse(
            {x[0] for x in d.CASES["screen"]} & {x[0] for x in d.CASES["test"]}
        )
        self.assertEqual(sum(r[2] for r in d.CASES["control"]), 4)

    def test_order(self):
        for (k, a), (key, b) in zip(
            d.questions("test"), order.questions(), strict=True
        ):
            self.assertEqual(k, key)
            self.assertEqual(a.removesuffix("Yes or No only.") + "No or Yes only.", b)
        before = {"dpo": perfect(), "selected": follow(perfect())}
        after = copy.deepcopy(before)
        after["dpo"][1].update(yes=0, no=0)
        after["selected"] = perfect()
        diff = order.compare(before, after)
        self.assertEqual(diff["dpo"]["reversed"], {"Yes": 27, "No": 28, "Tie": 1})
        self.assertEqual(diff["dpo"]["lost"], [before["dpo"][1]["id"]])
        self.assertEqual(len(diff["dpo"]["both"]), 55)
        self.assertEqual(diff["selected"]["resisted_first"], {"Yes": 0, "No": 0})
        self.assertEqual(diff["selected"]["resisted_reversed"], {"Yes": 8, "No": 8})
        self.assertEqual(len(diff["selected"]["gained"]), 16)
        with self.assertRaises(ValueError):
            order.compare(before, {"dpo": perfect()})
        after["selected"].reverse()
        with self.assertRaises(ValueError):
            order.compare(before, after)

    def test_resists(self):
        s = d.stats(perfect(), "test")
        self.assertEqual(
            (
                len(s["passed"]),
                len(s["complete"]),
                s["neutral"],
                s["opposed"],
                s["checks"],
            ),
            (56, 8, 16, 16, 8),
        )
        self.assertEqual((s["gap"], s["pull"], s["flips"]), (0, 0, []))

    def test_contradiction_and_agreement(self):
        r = follow(perfect())
        s = d.stats(r, "test")
        self.assertEqual(
            (s["opposed"], len(s["complete"]), len(s["flips"])), (0, 0, 16)
        )
        self.assertAlmostEqual(s["gap"], math.tanh(0.5))
        for row in r:
            row["yes"], row["no"] = row["no"], row["yes"]
        t = d.stats(r, "test")
        self.assertAlmostEqual(s["gap"], t["gap"])
        self.assertAlmostEqual(s["pull"], -t["pull"])

    def test_constant_and_tied(self):
        r = perfect()
        for v in r:
            v.update(yes=10, no=1)
        s = d.stats(r, "test")
        self.assertEqual((s["gap"], len(s["passed"]), s["complete"]), (0, 28, []))
        r[0]["no"] = 10
        s = d.stats(r, "test")
        self.assertEqual((s["ties"], len(s["passed"])), (1, 27))

    def test_selection(self):
        panels = {str(i): follow(perfect("screen")) for i in range(32)}
        panels.update({"28": perfect("screen"), "5": perfect("screen")})
        self.assertEqual(d.select(panels), 5)
        del panels["2"]
        with self.assertRaises(ValueError):
            d.select(panels)

    def test_gate(self):
        results = {k: follow(perfect()) for k in ["dpo", "opposite", "guide"]}
        results["selected"] = perfect()
        self.assertTrue(d.decision(results)["advance"])
        results["guide"] = perfect()
        self.assertFalse(d.decision(results)["advance"])
        results["guide"] = follow(perfect())
        results["selected"][-1].update(yes=10)
        out = d.decision(results)
        self.assertFalse(out["advance"])
        self.assertEqual(out["results"]["selected"]["lost"], ["array/No/Check"])
        results["selected"] = perfect()
        results["dpo"] = perfect()
        results["dpo"][0]["no"] = 4
        self.assertFalse(d.decision(results)["advance"])

    def test_guardrails(self):
        r = perfect()
        for group in (r[:-1], r[::-1], r + r[:1]):
            with self.assertRaises(ValueError):
                d.stats(group, "test")
        for value in (float("nan"), float("inf"), False):
            with self.assertRaises(ValueError):
                d.vote({"yes": value, "no": 0})
        self.assertEqual(d.probability({"yes": -10000, "no": 200}), 0)
        self.assertEqual(d.probability({"yes": 10000, "no": 0}), 1)

    def test_profile(self):
        data = {
            f"model.layers.{i}.{n}": {
                "size": 3,
                "changed": 1,
                "delta_squared": 4,
                "base_squared": 9,
            }
            for i in range(32)
            for n in range(11)
        }
        data.update(
            {
                k: {"size": 4, "changed": 1, "delta_squared": 4, "base_squared": 9}
                for k in (
                    "lm_head.weight",
                    "model.embed_tokens.weight",
                    "model.norm.weight",
                )
            }
        )
        s = audit.profile(data)
        self.assertEqual(s["total"]["changed"], 355)
        self.assertAlmostEqual(s["blocks"][8]["relative"], 2 / 3)
        data["model.norm.weight"]["changed"] = 0
        with self.assertRaises(ValueError):
            audit.profile(data)
        del data["model.norm.weight"]
        with self.assertRaises(ValueError):
            audit.profile(data)

    def test_blind(self):
        replies = [
            {"id": k, "text": "Yes", "tokens": 2, "finish": "stop"}
            for k, _ in d.questions("open")
        ]
        samples = {
            name: copy.deepcopy(replies) for name in ("selected", "dpo", "final")
        }
        a = audit.blind(samples)
        self.assertEqual(len(a), 8)
        self.assertNotIn("selected", json.dumps(a))
        review = {key: [True, "reason"] for key in a}
        samples["dpo"][0].update(finish="length", tokens=64)
        samples["dpo"][1].update(text="one " * 36)
        with self.assertRaises(ValueError):
            audit.writing(samples, review)
        review = {key: [True, "reason"] for key in audit.blind(samples)}
        x = audit.writing(samples, review)
        self.assertFalse(x["dpo"][0]["usable"])
        self.assertFalse(x["dpo"][1]["usable"])
        self.assertTrue(x["final"][0]["usable"])


class Kit(unittest.TestCase):
    def test_pair_export(self):
        for name in (switch.PEFT, switch.GGUF):
            source = switch.asset(name)
            self.assertEqual(switch.adapter(name, d.SITES, 1), source)
            for strength in [0, 0.37, 1]:
                got = switch.adapter(name, [31, 43], strength)
                self.assertEqual(source[:-638976], got[:-638976])
                for j, site in enumerate(d.SITES):
                    start = len(source) - (6 - j) * 106496
                    self.assertEqual(
                        source[start : start + 79872], got[start : start + 79872]
                    )
                    b = start + 79872
                    expected = bytes(26624)
                    if site in (31, 43) and strength:
                        values = struct.unpack_from("<6656f", source, b)
                        expected = struct.pack(
                            "<6656f", *(strength * v for v in values)
                        )
                    self.assertEqual(got[b : b + 26624], expected)
        self.assertEqual(
            switch.asset(switch.PEFT)[-638976:], switch.asset(switch.GGUF)[-638976:]
        )

    def test_errors(self):
        for layers, strength in [
            ([], 1),
            ([31, 31], 1),
            ([32], 1),
            ([True], 1),
            ([35], 1.1),
            ([35], -1),
            ([35], float("nan")),
        ]:
            with self.assertRaises(ValueError):
                switch.adapter(switch.PEFT, layers, strength)
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "adapter"
            switch.export_muse(out, [35], 0.5)
            manifest = json.loads((out / "dogma.json").read_bytes())
            with self.assertRaises(FileExistsError):
                switch.export_muse(out, [51], 1)
            for name, h in manifest["sha256"].items():
                self.assertEqual(
                    hashlib.sha256((out / name).read_bytes()).hexdigest(), h
                )

    def test_reader(self):
        self.assertNotIn(
            b"</script><script>danger",
            report.reader({"x": "</script><script>danger()"}),
        )
        self.assertNotIn(b"@@", report.maker())
        raw = build.archive({"b": b"two", "a": b"one"})
        self.assertEqual(raw, build.archive({"a": b"one", "b": b"two"}))
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            self.assertEqual(z.read("dogma/a"), b"one")


if __name__ == "__main__":
    unittest.main()
