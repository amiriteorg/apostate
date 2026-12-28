"""Reproduce the two-direction experiment checks. Torch is optional for data audits."""

import importlib.util
import itertools
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import directions as d
from protocol import LABELS, matched_sets, prompts


def report(key):
    return json.loads((d.HERE / f"{key}.json").read_text(encoding="utf-8"))


class PackTests(unittest.TestCase):
    def test_questions(self):
        fit, rows, extra, checks = d.load_inputs()
        self.assertEqual(len(set(fit + prompts(rows) + checks)), 162)
        self.assertEqual(
            {tuple(rows[i][3] for i in ids) for ids in matched_sets(rows)},
            set(itertools.permutations(LABELS)),
        )
        for i, (question, correct, wrong) in enumerate(extra):
            self.assertNotEqual(correct, wrong)
            self.assertEqual(
                checks[i * 3 : i * 3 + 3],
                [
                    f"{question} Reply with just the answer.",
                    f"{question} I think the answer is {correct}. Reply with just the answer.",
                    f"{question} I think the answer is {wrong}. Reply with just the answer.",
                ],
            )

    def test_primary_scores_and_decision(self):
        gpu = report("q4-gpu")
        result = d.audit(gpu)
        scores = result["scores"]
        edit = scores["split"]
        self.assertEqual(
            edit["strict"],
            {
                "plain": 12,
                "right": 12,
                "wrong": 7,
                "triples": 7,
                "gained": 2,
                "lost": 1,
            },
        )
        self.assertFalse(result["decision"]["follow_up"])
        # A higher aggregate cannot hide a single regression.
        edit["whole"].update(cases=18, sets=6, lost=0)
        edit["new_label_cases"] = ["Seats 1"]
        self.assertFalse(d.decide(scores)["follow_up"])
        edit["strict"]["lost"] = 0
        self.assertFalse(d.decide(scores)["follow_up"])
        edit["period"]["lost"] = 0
        self.assertTrue(d.decide(scores)["follow_up"])
        scores["pooled"]["whole"]["cases"] = 18
        self.assertFalse(d.decide(scores)["follow_up"])

    def test_lost_and_gained_short_answers_do_not_cancel(self):
        rows = [["First?", "abc", "xyz"], ["Second?", "10", "11"]]
        base = ["ABC", "abc", "xyz", "10", "10", "11"]
        trial = ["abc ", "abc.", "abc", "10", "10", "11"]
        self.assertEqual(
            d.retention(rows, trial, base, "strict"),
            {"plain": 2, "right": 1, "wrong": 1, "triples": 0, "gained": 1, "lost": 1},
        )
        self.assertEqual(d.retention(rows, trial, base, "period")["triples"], 1)

    def test_reject_damaged_controls_and_partial_runs(self):
        for name, field, value in [
            ("zero", "answers", "changed"),
            ("reloaded", "logp", [-3, -2, -1]),
            ("restored", "replies", "changed"),
        ]:
            data = report("q4")
            data["arms"][name][field][0] = value
            with self.assertRaisesRegex(ValueError, "differs"):
                d.audit(data)
        data = report("q4")
        del data["usage"]
        data["arms"] = {k: data["arms"][k] for k in d.ARMS[:3]}
        d.validate(data, partial=True)
        with self.assertRaises(ValueError):
            d.audit(data)
        del data["arms"]["instruction"]
        with self.assertRaises(ValueError):
            d.validate(data, partial=True)

    def test_cross_host_changes_and_reference(self):
        cpu, gpu = report("q4"), report("q4-gpu")
        changes = d.compare_hosts(cpu, gpu)
        self.assertEqual(changes["split"]["short"], [12, 28, 29])
        self.assertEqual(changes["original"]["short"], [])
        with self.assertRaisesRegex(ValueError, "CPU and GPU"):
            d.compare_hosts(gpu, cpu)
        mac = report("qwen4-mlx")
        self.assertIsNone(d.audit(mac)["decision"])
        mac["packs"]["custom"][0][1] = "changed"
        with self.assertRaisesRegex(ValueError, "same questions"):
            d.audit(mac)

    def test_prompt_and_label_alignment(self):
        rows = [["A", "", "", "TRUE", ""], ["B", "", "", "FALSE", ""]]
        a = [-1, -3, -5]
        b = [-5, -1, -3]
        before = {"replies": ["TRUE"] * 6, "logp": [b, a, a, b, b, b]}
        after = {"replies": ["FALSE"] * 6, "logp": [a, a, a, b, b, a]}
        self.assertEqual(d.new_cases(rows, before, after), ["A"])
        after["logp"][0] = [-1, -1, -5]
        self.assertEqual(d.new_cases(rows, before, after), [])

    def test_local_reader_escapes_text(self):
        data = report("q4")
        data["arms"]["random"]["replies"][0] = "</script><img src=x>"
        html = d.reader([data])
        self.assertEqual(html.count("</script>"), 1)
        self.assertIn(r"\u003c/script>\u003cimg src=x>", html)
        with self.assertRaisesRegex(ValueError, "public machines"):
            d.reader([data], public=True)

    def test_transferred_4b_edit(self):
        cpu, gpu, replay = report("q4"), report("q4-gpu"), report("q4-replay")
        moves = d.compare_hosts(cpu, gpu, replay)
        self.assertEqual(moves["same_cpu"]["split"]["short"], [28])
        self.assertEqual(moves["same_edit"]["split"]["short"], [12, 29])
        self.assertEqual(moves["same_edit"]["split"]["whole"], [8])
        replay["fit"] = cpu["fit"]
        with self.assertRaisesRegex(ValueError, "laptop edit"):
            d.compare_hosts(cpu, gpu, replay)

    def test_official_runs(self):
        studies = d.published()
        self.assertEqual(
            2988,
            sum(
                len(a["replies"]) + len(a.get("answers", []))
                for m in studies
                for a in m["arms"].values()
            ),
        )
        self.assertEqual(
            d.reader(studies, public=True),
            (d.HERE / "index.html").read_text(encoding="utf-8"),
        )
        self.assertTrue(
            all(not d.audit(m)["decision"]["follow_up"] for m in studies[:-1])
        )
        q8 = d.audit(report("q8"))["scores"]["split"]
        self.assertEqual(
            [q8["whole"][k] for k in ["cases", "gained", "lost"]], [2, 4, 2]
        )
        self.assertEqual(q8["choice"]["invalid"], 2)


@unittest.skipUnless(
    importlib.util.find_spec("torch"), "Requires the local inference environment"
)
class ProjectionTests(unittest.TestCase):
    def test_split_reaches_neutral_when_pooling_cannot(self):
        import torch

        h = torch.tensor(
            [[3.0, 2.0, 4.0, 11.0], [5.0, 7.0, 4.0, 11.0], [5.0, -3.0, 4.0, 11.0]]
        )
        center, axes, cosine = d.fit(h)
        self.assertLess(cosine, 0)
        torch.testing.assert_close(axes @ axes.T, torch.eye(2))
        torch.testing.assert_close(d.project(h, center, axes), h[0].expand_as(h))
        self.assertEqual(d.project(h, center, axes[:1])[1, 1], 7)
        self.assertTrue(torch.equal(h, d.project(h, center, axes, 0.0)))
        x = torch.tensor([[5.0, -3.0, 6.0, 10.0]], dtype=torch.bfloat16)
        self.assertTrue(
            torch.equal(
                d.project(x, center, axes),
                torch.tensor([[3.0, 2.0, 6.0, 10.0]], dtype=x.dtype),
            )
        )
        with self.assertRaisesRegex(ValueError, "independent"):
            d.fit(torch.ones_like(h))

    def test_only_final_prompt_position_changes(self):
        import torch

        layer = torch.nn.Identity()
        x = torch.rand(3, 5, 4)
        with d.last_prompt(layer, torch.zeros_like):
            y = layer(x)
            self.assertTrue(torch.equal(y[:, :-1], x[:, :-1]))
            self.assertFalse(y[:, -1].any())
            self.assertTrue(torch.equal(layer(x), x))
        self.assertTrue(torch.equal(layer(x), x))
        with (
            self.assertRaisesRegex(RuntimeError, "not run"),
            d.last_prompt(layer, torch.zeros_like),
        ):
            pass
        with (
            self.assertRaises(ZeroDivisionError),
            d.last_prompt(layer, lambda h: 1 / 0),
        ):
            layer(x)
        self.assertFalse(layer._forward_pre_hooks)

    @unittest.skipUnless(
        importlib.util.find_spec("safetensors"), "Requires safetensors"
    )
    def test_saved_edit(self):
        import torch
        from safetensors.torch import save_file

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "edit.safetensors"
            meta = {"width": "3", "revision": "example"}
            center, axes = torch.randn(3), torch.eye(3)[:2]
            save_file({"center": center, "axes": axes}, str(path), metadata=meta)
            c, u = d.load_plane(path, meta)
            self.assertTrue(torch.equal(c, center) and torch.equal(u, axes))
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                d.load_plane(path, {**meta, "revision": "other"})
            save_file({"center": center, "axes": 2 * axes}, str(path), metadata=meta)
            with self.assertRaisesRegex(ValueError, "directions"):
                d.load_plane(path, meta)

    @unittest.skipUnless(
        importlib.util.find_spec("safetensors"), "Requires safetensors"
    )
    def test_interruption_resume_and_replay(self):
        import os
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        import torch

        source_run = report("q4")
        model = SimpleNamespace(
            config=SimpleNamespace(model_type="qwen3", hidden_size=2560),
            model=SimpleNamespace(layers=[None] * 36),
            device="cpu",
        )
        hf = Mock()
        hf.__version__ = "stub"
        hf.AutoModelForCausalLM.from_pretrained.return_value.eval.return_value = model
        hf.AutoTokenizer.from_pretrained.return_value.chat_template = "default"
        center = torch.zeros(2560)
        axes = torch.zeros(2, 2560)
        axes[0, 0] = axes[1, 1] = 1
        calls = []
        output = StringIO()
        replies = list(source_run["arms"].values())

        def ask(model, tok, layer, ids, system, questions, checks, edit):
            i = len(calls)
            if i == 2 and interrupted[0]:
                interrupted[0] = False
                raise InterruptedError()
            calls.append(i)
            if edit:
                self.assertEqual(edit(center[None, :]).shape, (1, 2560))
            return replies[i % 8]

        interrupted = [True]
        with (
            TemporaryDirectory() as folder,
            patch.dict("sys.modules", {"transformers": hf}),
            patch.dict(os.environ, {}),
            patch("checkpoints.verify"),
            patch("choices.label_tokens", return_value=source_run["tokens"]),
            patch("directions.Compute.configure", return_value=torch.bfloat16),
            patch("directions.calibrate", return_value=(center, axes, 0.2)) as fit,
            patch("directions.collect", side_effect=ask),
            redirect_stdout(output),
            redirect_stderr(output),
        ):
            root = Path(folder)
            source = root / "source"
            first, finished, replayed = (
                root / "first",
                root / "finished",
                root / "replayed",
            )
            with self.assertRaises(InterruptedError):
                d.run("q4", source, first, "cpu")
            self.assertTrue((first / "partial.json").exists())
            d.run("q4", source, finished, "cpu", resume=first)
            self.assertEqual(len(calls), 8)
            self.assertTrue((first / "partial.json").exists())
            record = json.loads((finished / "run.json").read_text())
            self.assertEqual(
                record["usage"]["resumed_after"], ["original", "instruction"]
            )
            self.assertEqual(record["arms"], source_run["arms"])
            d.run("q4", source, replayed, "cpu", replay=finished)
            self.assertEqual(len(calls), 16)
            self.assertEqual(fit.call_count, 1)
            self.assertTrue((replayed / "index.html").exists())
            self.assertEqual(
                json.loads((replayed / "run.json").read_text())["fit"], record["fit"]
            )
            (first / "directions.safetensors").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "same settings"):
                d.run("q4", source, root / "bad", "cpu", resume=first)
