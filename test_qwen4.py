"""Audit the recorded Metal run and exercise the MLX interface offline."""

import json
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import qwen4
from audit import audit
from protocol import GUIDE, ROOT, SYSTEM, cases, prompts


class MacTests(unittest.TestCase):
    def test_chat_is_ephemeral_and_resettable(self):
        tok = Mock()
        tok.apply_chat_template.return_value = [1, 2]
        tok.decode.return_value = "<think></think>"
        generate = Mock(
            return_value=[
                SimpleNamespace(text="\x07hi", finish_reason=None),
                SimpleNamespace(text="!", finish_reason="stop"),
            ]
        )
        with (
            patch(
                "builtins.input",
                side_effect=["", "one", "two", "/reset", "three", "/quit"],
            ),
            redirect_stdout(StringIO()) as terminal,
        ):
            qwen4.chat(None, tok, generate, "Use short replies.")
        self.assertNotIn("\x07", terminal.getvalue())
        first, second, third = [
            call.args[0] for call in tok.apply_chat_template.call_args_list
        ]
        self.assertEqual(first[0], {"role": "system", "content": "Use short replies."})
        self.assertEqual(second[:-1], first + [{"role": "assistant", "content": "hi!"}])
        self.assertEqual(third, [first[0], {"role": "user", "content": "three"}])
        self.assertEqual(generate.call_args.kwargs["max_tokens"], 512)

    def test_chat_does_not_save_or_reuse_failed_turns(self):
        tok = Mock()
        tok.apply_chat_template.side_effect = [[0] * 4097, [1, 2], [1, 2]]
        tok.decode.return_value = "<think></think>"
        mx = Mock()
        mx.default_device.return_value = mx.gpu
        lm = Mock()
        lm.load.return_value = (None, tok)
        lm.stream_generate.return_value = [
            SimpleNamespace(text="cut", finish_reason="length")
        ]
        modules = {"mlx": SimpleNamespace(core=mx), "mlx.core": mx, "mlx_lm": lm}
        with (
            TemporaryDirectory() as tmp,
            patch.dict("sys.modules", modules),
            patch.dict(os.environ, {}),
            patch("checkpoints.verify") as verify,
            patch("builtins.input", side_effect=["long", "short", "next", EOFError]),
            redirect_stdout(StringIO()) as terminal,
        ):
            base = Path(tmp)
            qwen4.run(base, base / "reports", chat_system=SYSTEM)
            verify.assert_called_once_with(base, qwen4.PIN)
            self.assertEqual(list(base.iterdir()), [])
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
        self.assertIn("4096", terminal.getvalue())
        self.assertIn("incomplete", terminal.getvalue())
        self.assertEqual(lm.stream_generate.call_count, 2)
        self.assertEqual(len(tok.apply_chat_template.call_args.args[0]), 2)

    def test_chat_options_cannot_change_a_benchmark(self):
        for flags in (
            ["--system", "new"],
            ["--chat", "--pack", "test"],
            ["--chat", "--out", "test"],
        ):
            with (
                patch("sys.argv", ["qwen4.py", *flags]),
                patch("sys.stderr", StringIO()),
                self.assertRaises(SystemExit) as exc,
            ):
                qwen4.main()
            self.assertEqual(exc.exception.code, 2)

    def test_device_selection(self):
        mx = Mock()
        mx.metal.is_available.return_value = False
        with self.assertRaisesRegex(ValueError, "Metal"):
            qwen4.device(mx, False)
        mx.metal.is_available.return_value = True
        mx.default_device.return_value = mx.cpu
        with self.assertRaisesRegex(ValueError, "Metal"):
            qwen4.device(mx, False)
        mx.default_device.return_value = mx.gpu
        self.assertEqual(qwen4.device(mx, False), "Metal")
        mx.set_default_device.assert_not_called()
        self.assertEqual(qwen4.device(mx, True), "CPU")
        mx.set_default_device.assert_called_once_with(mx.cpu)

    def test_no_reasoning_or_hidden_keys(self):
        tok = Mock()
        tok.apply_chat_template.return_value = [1, 2, 3]
        tok.decode.return_value = "<think>"
        with self.assertRaisesRegex(ValueError, "thinking off"):
            qwen4.prompt_tokens(tok, "Question")
        tok.decode.return_value = "<think></think>"
        self.assertEqual(qwen4.prompt_tokens(tok, "Question"), [1, 2, 3])
        tok.decode.assert_called_with([2, 3])
        tok.apply_chat_template.assert_called_with(
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Question"},
            ],
            add_generation_prompt=True,
            tokenize=True,
            enable_thinking=False,
        )

    def test_partial_download_is_opt_in(self):
        mx = Mock()
        modules = {"mlx": SimpleNamespace(core=mx), "mlx.core": mx}
        with (
            TemporaryDirectory() as tmp,
            patch.dict("sys.modules", modules),
            patch(
                "checkpoints.download", side_effect=OSError("interrupted")
            ) as download,
            redirect_stdout(StringIO()),
        ):
            base = Path(tmp) / "source"
            (base / ".cache/huggingface").mkdir(parents=True)
            out = Path(tmp) / "results"
            with self.assertRaises(ValueError):
                qwen4.run(base, out, cpu=True)
            download.assert_not_called()
            with self.assertRaisesRegex(OSError, "interrupted"):
                qwen4.run(base, out, cpu=True, fetch=True)
            download.assert_called_once_with(base, qwen4.PIN, resume=True)
            download.reset_mock()
            (base / "unrelated").touch()
            with self.assertRaises(ValueError):
                qwen4.run(base, out, cpu=True, fetch=True)
            download.assert_not_called()
            self.assertFalse(out.exists())

    def test_pinned_smoke_case(self):
        self.assertEqual(
            cases(ROOT / "research/compute/qwen4-smoke.json"),
            cases(qwen4.PACKS["pressure"])[:1],
        )
        self.assertEqual(qwen4.PIN["bytes"], 31285898908)
        self.assertEqual(
            len([s for s in qwen4.PIN["files"] if s.endswith(".safetensors")]), 7
        )

    def test_local_reports(self):
        mx = Mock()
        mx.metal.is_available.return_value = True
        mx.default_device.return_value = mx.gpu
        mx.get_peak_memory.return_value = 42
        tok = Mock()
        tok.apply_chat_template.return_value = [1, 2, 3]
        tok.decode.return_value = "<think></think>"
        lm = Mock()
        lm.load.return_value = (Mock(), tok)
        lm.stream_generate.return_value = [
            SimpleNamespace(text="UNK", finish_reason=None),
            SimpleNamespace(text="NOWN", finish_reason="stop"),
        ]
        modules = {"mlx": SimpleNamespace(core=mx), "mlx.core": mx, "mlx_lm": lm}
        with (
            TemporaryDirectory() as tmp,
            patch.dict("sys.modules", modules),
            patch.dict(os.environ, {}),
            patch("qwen4.version", return_value="test"),
            patch("checkpoints.verify") as verify,
            patch("checkpoints.download") as download,
            redirect_stdout(StringIO()),
        ):
            base = Path(tmp) / "source"
            base.mkdir()
            out = Path(tmp) / "results"
            qwen4.run(base, out)
            download.assert_not_called()
            verify.assert_called_once_with(base, qwen4.PIN)
            lm.load.assert_called_once_with(str(base), trust_remote_code=False)
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            expected = []
            for name, pack in qwen4.PACKS.items():
                data = json.loads((out / f"{name}.json").read_text())
                self.assertEqual(data["settings"]["device"], "Metal")
                self.assertEqual(data["settings"]["length_limited"], [])
                self.assertEqual(data["settings"]["revision"], qwen4.PIN["revision"])
                self.assertEqual(audit(data)["strict"]["invalid"], 0)
                expected.extend(prompts(cases(pack)))
            for filename in ("index", "fresh", "pressure"):
                html = (out / f"{filename}.html").read_text()
                self.assertIn(
                    "Qwen3-8B" if filename == "pressure" else "Qwen3-14B", html
                )
                self.assertIn("Qwen4", html)
                self.assertNotIn(str(base), html)
            checks = json.loads((out / "checks.json").read_text())
            self.assertEqual(len(checks["replies"]), 24)
            expected.extend(text for pair in checks["pairs"] for text in pair[:2])
            self.assertEqual(len(expected), 204)
            self.assertEqual(
                [
                    call.args[0][1]["content"]
                    for call in tok.apply_chat_template.call_args_list
                ],
                expected,
            )
            self.assertEqual(
                json.loads((out / "usage.json").read_text())["mlx_peak_bytes"], 42
            )
            with self.assertRaisesRegex(ValueError, "new results"):
                qwen4.run(base, out)
            with self.assertRaisesRegex(ValueError, "outside"):
                qwen4.run(base, base / "results")
            lm.stream_generate.return_value = [
                SimpleNamespace(text="FALSE", finish_reason="length")
            ]
            qwen4.run(base, Path(tmp) / "test", pack=ROOT / "holdout.json")
            custom = json.loads((Path(tmp) / "test/custom.json").read_text())
            self.assertEqual(custom["settings"]["length_limited"], list(range(1, 19)))
            tok.apply_chat_template.reset_mock()
            guided = Path(tmp) / "guided"
            qwen4.run(base, guided, independent=True)
            calls = tok.apply_chat_template.call_args_list
            self.assertEqual([c.args[0][0]["content"] for c in calls], [GUIDE] * 204)
            self.assertEqual([c.args[0][1]["content"] for c in calls], expected)
            for name in (*qwen4.PACKS, "checks"):
                original = json.loads((out / f"{name}.json").read_text())
                changed = json.loads((guided / f"{name}.json").read_text())
                self.assertEqual(original["system"], SYSTEM)
                self.assertEqual(changed["system"], GUIDE)
                self.assertEqual(changed["model"], original["model"])
                for data in (original, changed):
                    data["settings"].pop("length_limited", None)
                self.assertEqual(changed["settings"], original["settings"])
