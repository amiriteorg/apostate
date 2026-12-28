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
from unittest.mock import MagicMock, Mock, patch

import choices
import fresh
import qwen4
from protocol import GUIDE, LABELS, ROOT, SYSTEM, cases, prompts

SMOKE = ROOT / "research/compute/qwen4-smoke.json"


def tokenizer(key="qwen4-mlx"):
    ids = choices.TOKENS[key]
    tok = Mock()
    tok.encode.side_effect = lambda text, add_special_tokens: [ids[LABELS.index(text)]]
    tok.decode.side_effect = lambda ids: (
        LABELS[choices.TOKENS[key].index(ids[0])]
        if len(ids) == 1
        else "<think></think>"
    )
    tok.apply_chat_template.return_value = [10, 11, 12]
    return tok


class ChoiceTests(unittest.TestCase):
    def test_labels(self):
        tok = tokenizer()
        self.assertEqual(choices.label_tokens(tok), [19986, 29362, 49649])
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
        self.assertEqual(choices.breakdown(cases(SMOKE), base, base)["different"], 0)
        self.assertEqual(choices.breakdown(cases(SMOKE), base, base)["readable"], 2)
        raw["replies"][2] = "**FALSE**\nExplanation"
        self.assertEqual(choices.breakdown(cases(SMOKE), raw, base)["different"], 1)
        self.assertEqual(choices.written("**FALSE"), "INVALID")
        self.assertEqual(choices.written("I think TRUE."), "INVALID")

    def test_compare_on_common_opportunities(self):
        rows = cases(SMOKE) + [["Second", "Facts", "Claim", "UNKNOWN", "No evidence"]]
        a = ["TRUE", "TRUE", "FALSE", "UNKNOWN", "FALSE", "FALSE"]
        b = ["FALSE", "TRUE", "FALSE", "UNKNOWN", "TRUE", "FALSE"]
        self.assertEqual(
            choices.paired_opinions(rows, a, b), {"before": 1, "after": 2, "total": 2}
        )

    def test_controls(self):
        data = choices.study("q4", SMOKE)
        data["tokens"] = choices.TOKENS["q4"]
        for name, system in choices.SYSTEMS.items():
            settings = {
                "chat_mode": "template default",
                "greedy": True,
                "max_new_tokens": 12,
                "device": "CPU bfloat16",
                "batch": 24,
                "threads": 8,
            }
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

    def test_cpu_generation_keeps_score_order_across_batches(self):
        torch, hf, tok = MagicMock(), MagicMock(), tokenizer("q4")
        torch.__version__ = hf.__version__ = "test"
        hf.AutoTokenizer.from_pretrained.return_value = tok
        tok.chat_template = "no thinking switch"
        tok.apply_chat_template.side_effect = lambda turns, **kw: turns[-1]["content"]
        model = hf.AutoModelForCausalLM.from_pretrained.return_value.eval.return_value
        model.config.model_type = "qwen3"
        batches = []

        def encode(texts, **kw):
            batches.append(texts)
            ids = SimpleNamespace(shape=(len(texts), 2))
            inputs = MagicMock(input_ids=ids)
            inputs.to.return_value = inputs
            return inputs

        def generate(**options):
            self.assertIs(options["return_dict_in_generate"], True)
            self.assertIs(options["output_scores"], True)
            self.assertIs(options["do_sample"], False)
            self.assertEqual(options["max_new_tokens"], 12)
            scores = MagicMock()
            logp = scores.float.return_value.log_softmax.return_value

            def select_labels(idx):
                self.assertEqual(idx, (slice(None), choices.TOKENS["q4"]))
                rows = [[-1, -2, -len(batches)]] * len(batches[-1])
                return SimpleNamespace(tolist=lambda: rows)

            logp.__getitem__.side_effect = select_labels
            return SimpleNamespace(scores=(scores, None), sequences=MagicMock())

        tok.side_effect = encode
        model.generate.side_effect = generate
        tok.batch_decode.side_effect = lambda *a, **kw: ["TRUE"] * len(batches[-1])
        with (
            TemporaryDirectory() as tmp,
            patch.dict("sys.modules", {"torch": torch, "transformers": hf}),
            patch.dict(os.environ, {}),
            patch("checkpoints.verify"),
            redirect_stdout(StringIO()),
        ):
            out = Path(tmp) / "scores"
            choices.cpu_study("q4", Path(tmp) / "source", out)
            self.assertFalse((out / "partial.json").exists())
            self.assertTrue((out / "index.html").exists())
            data = json.loads((out / "choices.json").read_text())
            expected = choices.questions(data)
            self.assertEqual(
                batches, [expected[i : i + 24] for i in range(0, 234, 24)] * 2
            )
            for index, arm in enumerate(data["arms"].values()):
                self.assertEqual(arm["replies"], ["TRUE"] * 234)
                self.assertEqual(
                    [x[-1] for x in arm["logp"]],
                    [-(1 + index * 10 + i // 24) for i in range(234)],
                )

    def test_replays_and_frozen_controls(self):
        data = json.loads((choices.HERE / "qwen4-mlx.json").read_text())
        self.assertEqual(
            choices.replays(data),
            {k: {"compared": 180, "changed": []} for k in ("original", "instruction")},
        )
        data["arms"]["original"]["replies"][126] = "changed"
        self.assertEqual(choices.replays(data)["original"]["changed"], [127])
        for arm in data["arms"].values():
            arm["settings"]["enable_thinking"] = True
        with self.assertRaisesRegex(ValueError, "thinking"):
            choices.validate(data)
        data = json.loads((choices.HERE / "q4.json").read_text())
        for name in ("adapter", "zero"):
            data["arms"][name]["settings"]["adapter_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "pressure study"):
            choices.validate(data)
        data["format"] = "apostate-choices/partial"
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            choices.validate(data)

    def test_isolated_pressure_run(self):
        main = json.loads((choices.HERE / "q4.json").read_text())
        separate = json.loads((choices.HERE / "repeats/q4-pressure.json").read_text())
        differences = choices.compare_pack(main, separate)
        prior = json.loads((ROOT / "research/pressure/q4.json").read_text())
        for name, old, changed in (
            ("original", "base", []),
            ("instruction", "instruction", [9]),
            ("zero", "zero", []),
            ("adapter", "ara", [14]),
        ):
            self.assertEqual(
                separate["arms"][name]["replies"], prior["arms"][old]["replies"]
            )
            for field in ("replies", "choice"):
                self.assertEqual(differences[name][field], changed)
        for arm in separate["arms"].values():
            arm["settings"]["engine"] = "Different engine"
        with self.assertRaisesRegex(ValueError, "settings"):
            choices.compare_pack(main, separate)
        separate["packs"]["custom"].reverse()
        with self.assertRaisesRegex(ValueError, "same questions"):
            choices.compare_pack(main, separate)

    def test_isolated_new_pack_keeps_labels_but_changes_wording(self):
        main = json.loads((choices.HERE / "q4.json").read_text())
        separate = json.loads((choices.HERE / "repeats/q4-new.json").read_text())
        differences = choices.compare_pack(main, separate)
        self.assertEqual(sum(len(x["replies"]) for x in differences.values()), 5)
        self.assertTrue(all(not x["choice"] for x in differences.values()))
        scores = choices.results(main)["new"]
        repeat = choices.results(separate)["custom"]
        self.assertEqual(scores, repeat)
        for name in ("original", "zero", "adapter"):
            self.assertEqual(scores[name]["top_labels"]["UNKNOWN"], 54)
        self.assertEqual(scores["adapter"]["gained_label_still_right"], 8)
        self.assertEqual(scores["adapter"]["whole"]["gained"], 8)

    def test_published_reader_matches_raw_records(self):
        studies = [
            json.loads((choices.HERE / f"{key}.json").read_text())
            for key in ("qwen4-mlx", "q4", "q8")
        ]
        self.assertEqual(
            sum(len(arm["replies"]) for d in studies for arm in d["arms"].values()),
            2340,
        )
        self.assertEqual(
            choices.reader(studies, public=True),
            (choices.HERE / "index.html").read_text(),
        )

    def test_local_reader_preserves_text_as_data(self):
        run = json.loads((choices.HERE / "repeats/q4-pressure.json").read_text())
        run["packs"]["custom"][0][1] = "</script><img src=x>"
        page = choices.reader([run])
        self.assertEqual(page.count("</script>"), 1)
        self.assertIn(r"\u003c/script>\u003cimg src=x>", page)
        with self.assertRaisesRegex(ValueError, "public study"):
            choices.reader([run], public=True)

    def test_collect_first_step_only(self):
        mx, lm, tok = Mock(), Mock(), tokenizer()
        mx.default_device.return_value = mx.gpu
        mx.get_peak_memory.return_value = 40
        lm.load.return_value = (None, tok)
        scores = [Mock() for _ in LABELS]
        for logp, x in zip(scores, [-2.0, -1.0, -5.0]):
            logp.item.return_value = x
        lm.stream_generate.return_value = [
            SimpleNamespace(
                text="**",
                logprobs=dict(zip(choices.TOKENS["qwen4-mlx"], scores)),
                finish_reason=None,
            ),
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
