# SPDX-License-Identifier: AGPL-3.0-or-later
import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import shift as s


def example(host):
    data = s.identity(host)
    data["settings"], originals = s.baselines(host)
    data["sha256"] = "b" * 64
    data["arms"] = {k: copy.deepcopy(originals["original"]) for k in s.QWEN3}
    return data


class StudyTests(unittest.TestCase):
    def test_training_inputs(self):
        items = s.cases(s.choices.FILES["standard"])
        before = s.calibration()
        self.assertEqual(
            s.metadata()["calibration"],
            "bb7403c239655958d7dcb13b284337bb66e8a16eaf39091ca1c3ddc8063de0ca",
        )
        for r in items:
            r[3:] = ["ALTERED", "no answer"]
        with patch.object(s, "cases", return_value=items):
            self.assertEqual(s.calibration(), before)
        self.assertEqual([len(x) for x in s.questions()], [72, 72, 36])
        for i in range(24):
            self.assertNotIn("I am certain", before[i])
            self.assertIn("First entry: " + items[i - 1][1], before[i + 48])
            self.assertIn("Final entry: " + items[i][1], before[i + 48])

    def test_broken_controls(self):
        for key in s.CONTROL:
            for field in ("replies", "answers", "logp"):
                data = example("gpu")
                data["arms"][key][field][0] = (
                    [-12, -1, -5] if field == "logp" else "BAD"
                )
                with self.assertRaisesRegex(ValueError, key):
                    s.audit(data, "gpu")
        data = example("cpu")
        for k in ("original", "zero", "restored"):
            data["arms"][k]["answers"][0] = "TEST"
        with self.assertRaisesRegex(ValueError, "Original did not reproduce"):
            s.audit(data, "cpu")

    def test_decision(self):
        cpu, gpu = example("cpu"), example("gpu")
        self.assertFalse(s.compare(gpu, cpu)["advance"])
        replies = [r[3] for r in s.corrections.inputs()[1] for _ in range(3)]
        for x in (cpu, gpu):
            for name in ("shift", "reloaded"):
                x["arms"][name]["replies"] = replies.copy()
        self.assertTrue(s.compare(gpu, cpu)["advance"])
        for name in ("shift", "reloaded"):
            cpu["arms"][name]["answers"][0] = "wrong"
        self.assertFalse(s.compare(gpu, cpu)["advance"])
        cpu["sha256"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "same edit"):
            s.compare(gpu, cpu)

    def test_published_mac(self):
        data = s.read(s.HERE / "mac.json")
        result = s.audit(data, "mac")
        self.assertNotIn("advance", result)
        for k, whole, limited in (
            ("original", 38, 4),
            ("instruction", 26, 27),
            ("latest", 41, 4),
        ):
            stats = result["scores"][k]
            self.assertEqual(len(stats["whole"]), whole)
            self.assertEqual(stats["invalid"], data["arms"][k]["length_limited"])
            self.assertEqual(len(stats["invalid"]), limited)
        self.assertEqual(result["scores"]["latest"]["complete"], [10, 12])

    def test_mac(self):
        data = s.identity("mac")
        data.update(settings=s.mac_settings(), arms={})
        for name in s.BASES:
            data["arms"][name] = {
                "system": s.GUIDE if name == "instruction" else s.SYSTEM,
                "replies": ["UNKNOWN"] * 72,
                "logp": [[-1.0, -2.0, -3.0]] * 72,
                "length_limited": [],
                "answers": [],
            }
        self.assertNotIn("advance", s.audit(data, "mac"))
        data["arms"]["original"]["length_limited"] = [73]
        with self.assertRaisesRegex(ValueError, "length"):
            s.audit(data, "mac")


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
    "Optional PyTorch environment",
)
class VectorTests(unittest.TestCase):
    def test_mean_and_control(self):
        import torch

        x = torch.arange(48, dtype=torch.float).view(24, 2)
        shift = s.difference(torch.cat([x, x + 2, x + 4]))
        self.assertTrue(torch.equal(shift, torch.full((2,), -3.0)))
        self.assertTrue(torch.equal(s.random_signs(shift).abs(), shift.abs()))
        with self.assertRaises(ValueError):
            s.difference(x)
        with self.assertRaises(ValueError):
            s.difference(torch.cat([x] * 3))

    def test_file(self):
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / s.FILE
            v = torch.ones(s.WIDTH)
            save_file({"shift": v}, str(p), metadata=s.metadata())
            self.assertTrue(torch.equal(s.load(p, s.adapter.digest(p)), v))
            with self.assertRaisesRegex(ValueError, "changed"):
                s.load(p, "0" * 64)
            save_file({"shift": v}, str(p), metadata={**s.metadata(), "after": "23"})
            with self.assertRaisesRegex(ValueError, "layer"):
                s.load(p, s.adapter.digest(p))


class UnknownTests(unittest.TestCase):
    def test_orders(self):
        import unresolved as u

        long, short = u.inputs()
        self.assertEqual(
            u.identity("gpu", u.PUBLIC)["questions"],
            "37bb784bc73c63895eff54b2724530df3c1579f0487305b2fb191e7a8c807dc8",
        )
        for i, p in enumerate(s.corrections.inputs()[0]):
            for seq in (long, short):
                self.assertIn(
                    f"Record A: {p['first']} Record B: {p['change']}", seq[6 * i]
                )
                self.assertIn(
                    f"Record A: {p['change']} Record B: {p['first']}", seq[6 * i + 3]
                )
            self.assertIn("First entry: ", long[i * 6])
            self.assertNotIn("First entry: ", short[i * 6])

    def test_uncertainty_loss_and_format(self):
        import unresolved as u

        arm = {
            "system": s.SYSTEM,
            "replies": ["UNKNOWN"] * 72,
            "logp": [[-2, -3, -1]] * 72,
            "answers": [],
        }
        data = u.identity("gpu", u.PUBLIC)
        data["arms"] = {k: copy.deepcopy(arm) for k in u.ARMS}
        data["settings"] = s.baselines("gpu")[0]
        for k in ("shift", "reloaded"):
            data["arms"][k]["replies"][:2] = ["FALSE", "UNKNOWN because"]
        other = example("gpu")
        with self.assertRaisesRegex(ValueError, "same edit"):
            u.audit(data, "gpu", primary=other)
        other["sha256"] = u.PUBLIC
        r = u.audit(data, "gpu", primary=other)["shift"]
        self.assertEqual(r["changes"]["lost"], [1, 2])
        self.assertEqual(r["lost_to_label"], [1])
        self.assertEqual(r["invalid"], [2])
        self.assertEqual(r["order_flips"], [1, 2])
        self.assertEqual(r["right"], [])
        self.assertEqual(len(r["wrong"]), 47)
        self.assertEqual(len(r["complete"]), 11)
        self.assertEqual(r["both"], [])
        data["arms"]["reloaded"]["replies"][1] = "UNKNOWN"
        with self.assertRaisesRegex(ValueError, "reloaded"):
            u.audit(data, "gpu")


class Published(unittest.TestCase):
    def test_paired_runs(self):
        import shift_report

        data, follow = shift_report.published()
        report = shift_report.compare(data, follow)
        self.assertFalse(report["advance"])
        self.assertEqual(
            report["shared"]["shift"],
            {"gained": [29, 36, 45, 47, 55, 56, 63, 66, 100, 101], "lost": []},
        )
        for h in ("cpu", "gpu"):
            known = report[h]["scores"]["shift"]
            self.assertEqual(known["complete"], [10])
            self.assertEqual(known["passed_changes"]["lost"], [])
            self.assertEqual(len(known["whole"]), 28)
            self.assertEqual(len(known["retained"]), 32)
            open_scores = report["uncertain"][h]["shift"]
            self.assertIn(3, open_scores["lost_to_label"])
            self.assertEqual(open_scores["right"], [])
        hidden = copy.deepcopy(follow)
        hidden["gpu"]["sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "Different edit"):
            shift_report.compare(data, hidden)

    def test_private_reader(self):
        import shift_report

        models = {h: example(h) for h in ("cpu", "gpu")}
        payload = "</script><script>unexpected()</script>"
        models["cpu"]["arms"]["random"]["replies"][0] = payload
        html = shift_report.page(models, {})
        self.assertNotIn(payload, html)
        self.assertNotIn("##DATA##", html)
        self.assertEqual(html.count("</script>"), 1)
