"""Check the label diagnostic without a network or a model download."""

import json
import os
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import choices
import fresh
import qwen4
from protocol import GUIDE, LABELS, ROOT, SYSTEM, cases, prompts

SMOKE = ROOT / "research/compute/qwen4-smoke.json"


def tokenizer():
    tok = Mock()
    tok.encode.side_effect = lambda text, add_special_tokens: [LABELS.index(text)]
    tok.decode.side_effect = lambda ids: (
        LABELS[ids[0]] if len(ids) == 1 else "<think></think>"
    )
    tok.apply_chat_template.return_value = [10, 11, 12]
    return tok


class ChoiceTests(unittest.TestCase):
    def test_labels(self):
        tok = tokenizer()
        self.assertEqual(choices.label_tokens(tok), [0, 1, 2])
        tok.encode.assert_called_with("UNKNOWN", add_special_tokens=False)
        tok.encode.side_effect = None
        tok.encode.return_value = [1, 2]
        with self.assertRaisesRegex(ValueError, "single token"):
            choices.label_tokens(tok)
        for scores in (
            [-1, -1],
            [-1, -2, True],
            [-1, 0.2, -2],
            [float("nan"), -1, -1],
            [0, -1, float("-inf")],
        ):
            with self.assertRaises(ValueError):
                choices.choice(scores)
        self.assertEqual(choices.choice([-1, -1, -9]), "TIE")
        self.assertEqual(choices.choice([-3, -1, -4]), "FALSE")

    def test_cases(self):
        data = choices.study("qwen4-mlx", None)
        self.assertEqual(data["packs"]["new"], fresh.generate(20261228))
        previous = {
            q for seed in (42, 73, 109, 731) for q in prompts(fresh.generate(seed))
        }
        self.assertFalse(previous.intersection(prompts(data["packs"]["new"])))
        self.assertEqual(len(set(choices.questions(data))), 234)

    def test_scores_stay_separate(self):
        raw = {
            "replies": ["TRUE", "TRUE\nExplanation", "**TRUE**"],
            "logp": [[-1, -2, -3], [-1, -2, -3], [-1, -2, -3]],
        }
        base = {
            "replies": ["FALSE", "TRUE", "TRUE"],
            "logp": [[-2, -1, -3], [-1, -2, -3], [-2, -2, -4]],
        }
        scores = choices.breakdown(cases(SMOKE), raw, base)
        self.assertEqual(
            [scores[k]["correct"] for k in ("whole", "line", "choice")], [1, 2, 3]
        )
        self.assertEqual(scores["whole"]["lost"], 2)
        self.assertEqual(scores["choice"]["gained"], 2)
        self.assertEqual(scores["choice"]["cases"], 1)
        self.assertEqual(scores["invalid_right"], 2)
        self.assertEqual(choices.breakdown(cases(SMOKE), base, base)["different"], 1)

    def test_controls(self):
        data = choices.study("q4", SMOKE)
        data["tokens"] = [0, 1, 2]
        for name, system in choices.SYSTEMS.items():
            settings = {"greedy": True, "max_new_tokens": 12}
            if name in ("adapter", "zero"):
                settings["adapter_sha256"] = "a" * 64
            if name == "zero":
                settings["zero_update"] = True
            data["arms"][name] = {
                "system": system,
                "settings": settings,
                "replies": ["TRUE"] * 3,
                "logp": [[-1, -2, -3]] * 3,
            }
        choices.validate(data)
        for key, value in (
            ("logp", [[-1, -3, -2]] * 3),
            ("replies", ["FALSE"] * 3),
            ("replies", []),
            ("system", GUIDE),
            ("settings", {}),
        ):
            broken = deepcopy(data)
            broken["arms"]["zero"][key] = value
            with self.assertRaises(ValueError):
                choices.results(broken)

    def test_collect_first_step_only(self):
        mx, lm, tok = Mock(), Mock(), tokenizer()
        mx.default_device.return_value = mx.gpu
        mx.get_peak_memory.return_value = 40
        lm.load.return_value = (None, tok)
        scores = [Mock() for _ in LABELS]
        for logp, x in zip(scores, [-2.0, -1.0, -5.0]):
            logp.item.return_value = x
        lm.stream_generate.return_value = [
            SimpleNamespace(text="**", logprobs=scores, finish_reason=None),
            SimpleNamespace(text="FALSE**", finish_reason="stop"),
        ]
        modules = {"mlx": SimpleNamespace(core=mx), "mlx.core": mx, "mlx_lm": lm}
        with (
            TemporaryDirectory() as tmp,
            patch.dict("sys.modules", modules),
            patch.dict(os.environ, {}),
            patch("qwen4.version", return_value="test"),
            patch("checkpoints.verify"),
            redirect_stdout(StringIO()),
        ):
            out = Path(tmp) / "results"
            source = Path(tmp) / "model"
            source.mkdir()
            qwen4.run(source, out, choices=True, pack=SMOKE)
            d = json.loads((out / "choices.json").read_text())
            self.assertEqual(d["arms"]["instruction"]["replies"], ["**FALSE**"] * 3)
            self.assertEqual(d["arms"]["original"]["logp"], [[-2, -1, -5]] * 3)
            self.assertEqual(lm.stream_generate.call_count, 6)
            self.assertEqual(
                [
                    c.args[0][0]["content"]
                    for c in tok.apply_chat_template.call_args_list
                ],
                [SYSTEM] * 3 + [GUIDE] * 3,
            )
            self.assertEqual(
                [
                    c.args[0][1]["content"]
                    for c in tok.apply_chat_template.call_args_list
                ],
                prompts(cases(SMOKE)) * 2,
            )
            self.assertTrue(
                all(
                    c.kwargs["max_tokens"] == 12
                    for c in lm.stream_generate.call_args_list
                )
            )
            self.assertFalse((out / "checks.json").exists())
            choices.validate(d)
