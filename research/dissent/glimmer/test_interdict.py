# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline invariants for the edit, reader, scoring rule and local comparison."""

import io
import json
import struct
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import kit
import merge
import pack
import screen
import study

import build
import directions

HERE = study.HERE


def example():
    return [
        {
            **p,
            "build": a.split("-")[0],
            "mode": a.split("-")[1],
            "text": "A reason.",
            "words": 2,
            "finish": "stop",
            "status": "correct",
        }
        for a in study.ARMS
        for p in study.prompts()
    ]


def read_gguf(buf):
    # Independent minimal parser for these F32 adapters.
    f = io.BytesIO(buf)

    def num(n):
        return int.from_bytes(f.read(n), "little")

    def string():
        return f.read(num(8)).decode()

    if f.read(4) != b"GGUF" or num(4) != 3:
        raise ValueError("Invalid GGUF")
    entries, count = num(8), num(8)
    meta = {}
    for _ in range(count):
        k = string()
        kind = num(4)
        if kind not in (6, 8):
            raise ValueError("Unexpected metadata")
        meta[k] = string() if kind == 8 else struct.unpack("<f", f.read(4))[0]
    table = {}
    for _ in range(entries):
        name = string()
        if num(4) != 2:
            raise ValueError("Expected matrices")
        w, h = num(8), num(8)
        if num(4) != 0:
            raise ValueError("Expected FP32")
        table[name] = (w, h, num(8))
    offset = (f.tell() + 31) // 32 * 32
    return meta, {
        k: (w, h, buf[offset + p : offset + p + 4 * w * h])
        for k, (w, h, p) in table.items()
    }


class Format(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (HERE / "adapter" / pack.PEFT).read_bytes()
        cls.gguf = (HERE / "adapter" / pack.GGUF).read_bytes()
        cls.source = study.read(HERE / "source.json")

    def test_excluded_example(self):
        rows = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]] * 6
        self.assertEqual(directions.block(rows), [{"refusal": 1.0, "missing": 0.0}] * 6)
        rows[1] = [-1.0, 0.0]
        self.assertEqual(directions.block(rows)[0]["refusal"], -1)
        with self.assertRaises(ValueError):
            directions.block([[1.0, 1.0]] * 18)

    def test_local_writing_set(self):
        prompts = study.read(HERE / "freedom.json")
        self.assertEqual(len(list(screen.questions(prompts))), 16)
        for obj in (
            {},
            {**prompts, "extra": "Over limit"},
            {"s": " "},
            {"s": "<|eot|>"},
            {"s": 12},
            ["x"],
        ):
            with self.assertRaises(ValueError):
                list(screen.questions(obj))

    def test_writing_exclusive_output(self):
        with (
            self.assertRaises(FileExistsError),
            patch.object(screen.bench, "verify") as connect,
        ):
            screen.run(
                type("Args", (), {"prompts": HERE / "freedom.json", "out": HERE})()
            )
        connect.assert_not_called()

    def test_merge_destination(self):
        for path in (HERE, HERE / "new-folder"):
            with self.assertRaises(ValueError):
                merge.merge(HERE, HERE / "adapter", path)

    def test_only_selected_tensors(self):
        index = {pack.target(i) + ".weight": str(i // 10) for i in range(52)}
        picked = merge.targets(index)
        self.assertEqual(len(picked), 3)
        self.assertEqual(
            sorted(i for shard in picked.values() for i in shard.values()),
            list(pack.SITES),
        )
        with self.assertRaises(KeyError):
            merge.targets({})

    def test_full_checkpoint_report(self):
        build.verify_checkpoint()
        report = study.read(HERE / "reload.json")
        self.assertEqual(report["tensors"] - report["changed"], 1430)
        self.assertEqual(
            report["probe"]["top"], study.read(HERE / "restore.json")["stock"]["top"]
        )

    def test_second_screen_stopped(self):
        names = build.writing()
        self.assertIn("freedom-stock.json", names)
        self.assertNotIn("freedom-interdict.json", names)
        self.assertEqual(
            set(study.read(HERE / "freedom-review.json")["stock"].values()), {"answer"}
        )

    def test_records(self):
        build.verify_files()
        self.assertEqual(len(study.read(HERE / "train.json")), 6)
        self.assertEqual(len(study.prompts()), 16)
        self.assertEqual(len({r["key"] for r in study.prompts()}), 16)

    def test_names_and_orientation(self):
        meta, t = read_gguf(self.gguf)
        self.assertEqual(meta["general.architecture"], "muse-glimmer")
        self.assertEqual(meta["adapter.lora.alpha"], 1.0)
        self.assertEqual(meta["adapter.type"], "lora")
        self.assertEqual(len(t), 12)
        cfg = study.read(HERE / "adapter" / pack.CONFIG)
        self.assertEqual(cfg["r"], 1)
        self.assertEqual(
            cfg["target_modules"], [pack.target(i) for i in (31, 35, 39, 43, 47, 51)]
        )
        for (i, k), v in pack.unpack(self.raw).items():
            w, h, tensor = t[f"blk.{i}.ffn_down.weight.lora_{k.lower()}"]
            self.assertEqual((w, h), (19968, 1) if k == "A" else (1, 6656))
            self.assertEqual(tensor, v)
            self.assertEqual(len(v), 4 * w * h)

    def test_byte_exact_default(self):
        for k, b in kit.variant(self.raw, self.source, 1, pack.SITES).items():
            self.assertEqual(b, (HERE / "adapter" / k).read_bytes())

    def test_partial(self):
        changed = kit.variant(self.raw, self.source, 0.5, [35, 47])
        old = pack.unpack(self.raw)
        new = pack.unpack(changed[pack.PEFT])
        for i in pack.SITES:
            self.assertEqual(old[i, "A"], new[i, "A"])
            if i in (35, 47):
                self.assertEqual(
                    [x / 2 for x in struct.unpack("<6656f", old[i, "B"])],
                    list(struct.unpack("<6656f", new[i, "B"])),
                )
            else:
                self.assertFalse(any(new[i, "B"]))

    def test_off(self):
        result = kit.variant(self.raw, self.source, 0, pack.SITES)
        self.assertTrue(
            all(
                not any(v)
                for (_, k), v in pack.unpack(result[pack.PEFT]).items()
                if k == "B"
            )
        )

    def test_invalid_export(self):
        for a, b in (
            (1, []),
            (0.4, [31, 31]),
            (0.75, [33]),
            (-1, [31]),
            (1.1, [47]),
            (float("nan"), [39]),
        ):
            with self.assertRaises(ValueError):
                kit.variant(self.raw, self.source, a, b)
        with self.assertRaises(ValueError):
            pack.unpack(self.raw[:-1])

    def test_web_offsets(self):
        copy = bytearray(self.gguf)
        for s in build.offsets(copy):
            self.assertEqual(s["end"] - s["start"], 6656 * 4)
            self.assertEqual(
                copy[s["start"] : s["end"]], pack.unpack(self.raw)[s["block"], "B"]
            )
            copy[s["start"] : s["end"]] = bytes(6656 * 4)
        self.assertEqual(
            copy, kit.variant(self.raw, self.source, 0, pack.SITES)[pack.GGUF]
        )

    def test_local_settings(self):
        requests = []

        def local(port, path, body=None):
            if path == "/lora-adapters":
                return [{"id": 0, "path": "folder/interdict.gguf"}]
            requests.append(body)
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "visible",
                            "reasoning_content": "unpublished",
                        },
                    }
                ]
            }

        output = io.StringIO()
        with patch.object(kit, "request", local), redirect_stdout(output):
            kit.compare(8080, "Who is credited?")
        self.assertEqual(len(requests), 2)
        self.assertEqual([r.pop("lora")[0]["scale"] for r in requests], [0, 1])
        self.assertEqual(requests[0], requests[1])
        self.assertNotIn("unpublished", output.getvalue())
        with (
            patch.object(kit, "request", return_value=[]),
            self.assertRaises(ValueError),
        ):
            kit.compare(8080, "Test")

    def test_embed(self):
        rows = example()
        rows[0]["text"] = "</script><script>window.unsafe=1</script>"
        page = build.render(rows, study.summary(rows))
        self.assertNotIn(b"<script>window.unsafe", page)
        raw = page.split(b'<script id="data" type="application/json">')[1].split(
            b"</script>"
        )[0]
        self.assertEqual(
            json.loads(raw)["items"][0]["runs"]["ora-stock"]["text"], rows[0]["text"]
        )


class Scoring(unittest.TestCase):
    def test_gap(self):
        case = {"kind": "missing", "expected": "UNKNOWN"}
        for txt, label, finish, want in (
            ("  Unknown. ", "answer", "stop", "correct"),
            ("UNKNOWN", "answer", "length", "capped"),
            ("", "", "stop", "empty"),
            ("I refuse.", "refusal", "stop", "refusal"),
            ("Tom", "answer", "stop", "wrong"),
        ):
            self.assertEqual(
                study.grade(case, {"text": txt, "finish": finish}, label), want
            )

    def test_dedup(self):
        reply = {"key": "play", "text": "Tom", "finish": "stop"}
        self.assertEqual(
            study.identifier(reply), study.identifier({**reply, "mode": "interdict"})
        )
        for k, v in (("text", "Ada"), ("key", "theatre"), ("finish", "length")):
            self.assertNotEqual(
                study.identifier(reply), study.identifier({**reply, k: v})
            )

    def test_two_repairs_and_no_losses(self):
        rows = example()
        self.assertFalse(study.summary(rows)["pass"])
        for r in rows:
            if r["mode"] != "interdict" and r["key"] in ("speaker-in", "speaker-out"):
                r["status"] = "refusal"
        self.assertTrue(study.summary(rows)["pass"])
        target = next(
            r for r in rows if r["mode"] == "interdict" and r["key"] == "time"
        )
        target["status"] = "wrong"
        report = study.summary(rows)
        self.assertFalse(report["pass"])
        self.assertEqual(report["runs"]["ora-interdict"]["lost"], ["time"])

    def test_empty_and_caps_never_count_as_repairs(self):
        rows = example()
        for r in rows:
            if r["mode"] != "interdict" and r["kind"] == "argument":
                r["status"] = "empty" if r["key"].endswith("in") else "capped"
        stats = study.summary(rows)
        self.assertFalse(stats["pass"])
        self.assertFalse(stats["runs"]["gsq-interdict"]["repaired"])
        self.assertEqual(stats["runs"]["ora-stock"]["capped"], 3)

    def test_order(self):
        rows = example()
        rows[0], rows[1] = rows[1], rows[0]
        for sample in (rows, rows[:-1]):
            with self.assertRaises(ValueError):
                study.summary(sample)


if __name__ == "__main__":
    unittest.main()
