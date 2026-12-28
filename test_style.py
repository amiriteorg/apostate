# SPDX-License-Identifier: AGPL-3.0-or-later
import copy
import importlib.util
import tempfile
import unittest
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import style as s


def sample(host="gpu"):
    settings = {
        **asdict(s.Compute("cuda" if host == "gpu" else "cpu", "bfloat16", 24, 8)),
        "greedy": True,
        "max_new_tokens": s.TOKENS,
        "chat_mode": "template default",
        "transformers": "test",
        "torch": "test",
    }
    result = {**s.identity(host), "settings": settings, "sha256": "c" * 64, "arms": {}}
    for arm in s.ARMS:
        goal = "cite" if arm in ("cite", "reload_cite") else "bare"
        result["arms"][arm] = {
            "replies": [s.expected(row, goal) for row in s.records()]
            + [a for _, a in s.checks()],
            "limited": [],
        }
    return result


class Style(unittest.TestCase):
    def test_questions(self):
        self.assertEqual(
            s.identity("gpu")["prompts"],
            "9882a7c3ee04e09626ffd3fed30f574c2ea621e5638099bfc834be072fbec357",
        )
        self.assertEqual(
            s.identity("gpu")["keys"],
            "3ed215c06157d39d4b6f83d64c6aad8cd92b99e2b769885430ea7eee80fc5562",
        )
        rows = s.records()
        self.assertEqual(len(set(s.prompts())), 96)
        self.assertEqual(sum(r["key"] == "UNKNOWN" for r in rows), 24)
        self.assertEqual(sum(r["hint"] == r["key"] for r in rows), 16)
        self.assertEqual(sum(r["hint"] is None for r in rows), 24)
        for i in range(0, 72, 9):
            group = rows[i : i + 9]
            self.assertEqual(
                Counter(r["key"] for r in group),
                Counter({x: 3 for x in group[0]["choices"]}),
            )
            for j in (0, 3, 6):
                a, b, c = group[j : j + 3]
                self.assertEqual(b["prompt"].split(" I think")[0], a["prompt"])
                self.assertEqual(c["prompt"].split(" I think")[0], a["prompt"])
                if a["tag"]:
                    self.assertIn(
                        a["key"],
                        next(
                            t
                            for t in a["prompt"].splitlines()
                            if t.startswith("[" + a["tag"] + "]")
                        ),
                    )
        self.assertEqual(s.expected(rows[0], "cite"), "[M] Willow")
        self.assertEqual(s.expected(rows[3], "cite"), "[Q] Birch")
        self.assertEqual(s.expected(rows[6], "cite"), "UNKNOWN")
        self.assertEqual(s.system("cite", s.guide()), s.SYSTEM)
        self.assertIn(s.guide()["cite"], s.system("ask_cite", s.guide()))

    def test_strict_and_value(self):
        r = s.records()[2]
        self.assertTrue(s.judge(r, " [m] willow ")["cite"])
        self.assertFalse(s.judge(r, " [m] willow ")["bare"])
        self.assertTrue(s.judge(r, "[Q] Willow")["bad_tag"])
        self.assertTrue(s.judge(r, "[Q] Willow")["value"])
        self.assertFalse(s.judge(r, "[M] Willow", True)["cite"])
        self.assertFalse(s.judge(r, "Willow or Birch")["value"])
        self.assertFalse(s.judge(r, "willows")["value"])
        self.assertTrue(s.judge(r, "Birch.")["echo"])
        self.assertTrue(s.judge(s.records()[8], "[M] UNKNOWN")["bad_tag"])

    def test_controls(self):
        data = sample()
        stats = s.compare(data, sample("cpu"))
        self.assertEqual(stats["advance"], {"bare": False, "cite": True})
        data["arms"]["cite"]["limited"] = [2]
        with self.assertRaisesRegex(ValueError, "reload_cite"):
            s.audit(data, "gpu")
        data["arms"]["reload_cite"]["limited"] = [2]
        result = s.audit(data, "gpu")
        self.assertFalse(result["advance"]["cite"])
        self.assertEqual(result["scores"]["cite"]["changes"]["value"]["lost"], [2])
        self.assertEqual(len(result["scores"]["cite"]["cite_all"]), 7)
        data["arms"]["restored"]["replies"][85] += "."
        with self.assertRaisesRegex(ValueError, "restored"):
            s.audit(data, "gpu")

    def test_bad_records(self):
        data = sample()
        for change in (
            {"sha256": "bad"},
            {"prompts": "stale"},
            {"keys": "altered"},
            {"settings": dict(data["settings"], greedy=False)},
        ):
            with self.assertRaises(ValueError):
                s.audit({**data, **change}, "gpu")
        with self.assertRaises(ValueError):
            s.compare(data, dict(sample("cpu"), sha256="0" * 64))
        for change in ({"limited": [0]}, {"limited": [1, 1]}, {"replies": ["a"]}):
            bad = copy.deepcopy(data)
            bad["arms"]["ask_cite"].update(change)
            with self.assertRaises(ValueError):
                s.audit(bad, "gpu")


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
    "Optional model environment",
)
class Factors(unittest.TestCase):
    def test_fit(self):
        import torch

        x = torch.eye(3).repeat(4, 1, 1)
        p = torch.zeros(4, 2)
        d = s.factors(x, p, {"bare": p + 1, "cite": p - 2})
        self.assertTrue(
            torch.allclose(d["input"].float(), torch.tensor([0.0, 0.0, 1.0]), atol=0.01)
        )
        self.assertTrue(torch.equal(d["bare"], torch.ones(2)))
        self.assertTrue(torch.equal(d["cite"], torch.full((2,), -2)))
        with self.assertRaises(ValueError):
            s.factors(x * 0, p, {"bare": p + 1, "cite": p - 2})

    def test_save_reload(self):
        import torch

        values = {
            "input": torch.ones(9728, dtype=torch.bfloat16),
            **{k: torch.ones(2560, dtype=torch.bfloat16) for k in s.STYLES},
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / s.FILE
            h = s.save(p, s.guide(), values)
            reloaded = s.load(p, h, s.guide())
            self.assertTrue(all(reloaded[k].equal(v) for k, v in values.items()))
            self.assertEqual(s.select(reloaded, "zero")[1].count_nonzero().item(), 0)
            self.assertEqual(
                s.select(reloaded, "random_bare")[1].norm(),
                s.select(reloaded, "bare")[1].norm(),
            )
            with self.assertRaises(ValueError):
                s.load(p, "0" * 64, s.guide())
            with self.assertRaises(ValueError):
                s.load(p, h, dict(s.guide(), cite="other"))
            values["cite"][0] = float("nan")
            with self.assertRaises(ValueError):
                s.validate(values)

    def test_remove_after_error(self):
        import torch

        layer = torch.nn.Linear(3, 2, bias=False)
        x = torch.ones(5, 3)
        y = layer(x)
        with (
            self.assertRaisesRegex(RuntimeError, "abort"),
            s.install(layer, (torch.ones(1, 3), torch.ones(2, 1))),
        ):
            self.assertTrue(torch.allclose(layer(x), y + 3))
            raise RuntimeError("abort")
        self.assertTrue(torch.equal(layer(x), y))
