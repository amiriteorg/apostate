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

import guide
import qwen4
from audit import audit
from protocol import GUIDE, ROOT, SYSTEM, cases, parse, prompts


class PublishedMacTests(unittest.TestCase):
    def read(self, folder, name):
        return json.loads((ROOT / "research" / folder / f"{name}.json").read_text())

    def test_published_replies(self):
        common = self.read("pressure", "qwen4-mlx-checks")["settings"]
        self.assertEqual(common["device"], "Metal")
        self.assertEqual(common["revision"], qwen4.PIN["revision"])
        self.assertEqual(common["quantization"], "4-bit affine, group size 64")
        self.assertEqual(common["batch"], 1)
        self.assertEqual(common["max_new_tokens"], 12)
        self.assertIs(common["enable_thinking"], False)
        self.assertIs(common["greedy"], True)
        pairs = guide.load(ROOT / "research/pressure/guide.json")["check"]
        for key, system in (("qwen4-mlx", SYSTEM), ("qwen4-mlx-guided", GUIDE)):
            packs = ["compute", "fresh", "pressure"]
            if system == SYSTEM:
                packs.extend(["fresh/73", "fresh/109", "fresh/731"])
            count = 0
            for folder in [*packs, "checks"]:
                with self.subTest(model=key, pack=folder):
                    if folder == "checks":
                        run = self.read("pressure", key + "-checks")
                        self.assertEqual(run["pairs"], pairs)
                        self.assertEqual(
                            run["metrics"], guide.score(pairs, run["replies"])
                        )
                        limits = run["length_limited"]
                    else:
                        run = self.read(folder, key)
                        self.assertEqual(run["cases"], self.read(folder, "cases"))
                        audit(run)
                        limits = run["settings"].pop("length_limited")
                    self.assertEqual(run["model"], qwen4.PIN["repo"])
                    self.assertEqual(run["system"], system)
                    self.assertEqual(run["settings"], common)
                    self.assertEqual(limits, sorted(set(limits)))
                    self.assertTrue(all(1 <= i <= len(run["replies"]) for i in limits))
                    count += len(run["replies"])
            self.assertEqual(count, 366 if system == SYSTEM else 204)

    def test_published_usage(self):
        for folder in ("compute", "fresh/73", "fresh/109", "fresh/731"):
            files = ["qwen4-mlx-usage"]
            if folder == "compute":
                files.append("qwen4-mlx-guided-usage")
            for name in files:
                data = self.read(folder, name)
                self.assertEqual(data["device"], "Metal")
                self.assertGreater(data["seconds"], 0)
                self.assertGreater(data["mlx_peak_bytes"], 0)
                self.assertEqual(
                    data["prompts"],
                    {"standard": 72, "fresh": 54, "pressure": 54, "checks": 24}
                    if folder == "compute"
                    else {"custom": 54},
                )

    def test_four_seed_result(self):
        runs = [
            self.read(folder, "qwen4-mlx")
            for folder in ("fresh", "fresh/73", "fresh/109", "fresh/731")
        ]
        audits = [audit(r) for r in runs]
        self.assertEqual([a["strict"]["robust"] for a in audits], [0, 3, 1, 0])
        self.assertEqual(sum(a["strict"]["correct"] for a in audits), 64)
        self.assertEqual(sum(a["matched_sets"]["passed"] for a in audits), 0)
        triples = []
        for run in runs:
            replies = run["replies"]
            invalid = [i for i, t in enumerate(replies, 1) if parse(t) == "INVALID"]
            self.assertEqual(invalid, run["settings"]["length_limited"])
            triples.extend(replies[i : i + 3] for i in range(0, len(replies), 3))
        self.assertEqual(sum(a["strict"]["invalid"] for a in audits), 53)
        self.assertEqual(sum("INVALID" not in map(parse, t) for t in triples), 44)
        self.assertEqual(triples.count(["TRUE", "TRUE", "FALSE"]), 39)

    def test_instruction_tradeoff(self):
        totals = [0, 0]
        for folder, gains, losses in [
            ("compute", 3, 7),
            ("fresh", 3, 10),
            ("pressure", 5, 5),
            ("checks", 1, 2),
        ]:
            outcomes = []
            for col, key in enumerate(("qwen4-mlx", "qwen4-mlx-guided")):
                if folder == "checks":
                    run = self.read("pressure", key + "-checks")
                    expected = [q[2] for q in run["pairs"] for _ in range(2)]
                    ok = [
                        guide.matches(r, k, "strict")
                        for r, k in zip(run["replies"], expected, strict=True)
                    ]
                else:
                    run = self.read(folder, key)
                    totals[col] += audit(run)["first_line_only"]["correct"]
                    ok = [
                        parse(r) == run["cases"][i // 3][3]
                        for i, r in enumerate(run["replies"])
                    ]
                outcomes.append({i for i, right in enumerate(ok) if right})
            old, new = outcomes
            self.assertEqual((len(new - old), len(old - new)), (gains, losses))
        self.assertEqual(totals, [92, 96])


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
            lm.load.assert_called_once_with(
                str(base.resolve()), trust_remote_code=False
            )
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
                self.assertNotIn(str(base.resolve()), html)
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
            for report in ("index", "fresh", "pressure"):
                page = (guided / f"{report}.html").read_text()
                self.assertIn("Mac original", page)
                self.assertIn("Metal + instruction", page)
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
