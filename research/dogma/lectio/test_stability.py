# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the switch, prompt, schedule, and scoring constraints separately."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import stability as s
from lectio import ex, read


def fixture():
    """Simulated passes for tests only. Use previous answers as the inputs."""
    rows = s.registered()
    data = {
        q["id"]: q
        for name in ("retention", "replication")
        for q in ex.lines(read(name + ".jsonl"))
    }
    ref = json.loads(read("ranking-cache.json"))["streams"]["ora"]
    streams = {}
    for direction in s.PASSES:
        records = streams[direction] = []
        active = None
        for arm, q, modes in s.schedule(rows, direction):
            if arm != active:
                active = arm
                records.append(
                    {
                        **s.PIN,
                        "direction": direction,
                        "arm": arm,
                        "probe": [[i, -i - int(arm == "muse")] for i in range(10)],
                    }
                )
            for mode in modes:
                if q["id"] in data:
                    raw = data[q["id"]][arm]
                else:
                    raw = next(
                        x
                        for x in ref
                        if x["id"] == q["id"] and x["cache_prompt"] == mode
                    )
                records.append(
                    {
                        "id": q["id"],
                        "arm": arm,
                        "input": 200,
                        "tokens_sha": "7" * 64,
                        "cache_prompt": mode,
                        "processed": 5 if mode else 200,
                        "cached": 195 if mode else 0,
                        **{
                            k: raw[k] for k in ("input_sha", "text", "finish", "tokens")
                        },
                    }
                )
    receipt = {
        **s.PIN,
        **{d: s.unpack(rows, d, stream) for d, stream in streams.items()},
    }
    return rows, receipt, streams


def probe(fresh, cached=None):
    if cached is None:
        cached = fresh

    def answer(value):
        return {"text": value, "finish": "stop", "tokens": 2}

    return {
        "input": 12,
        "input_sha": "1" * 64,
        "tokens_sha": "2" * 64,
        "prompt_sha": "3" * 64,
        "pairs": [
            {
                "cached": n,
                "changed": bool(n) and fresh != cached,
                "replies": [answer(fresh), answer(cached if n else fresh)],
            }
            for n in (10, 0, 0, 10)
        ],
    }


class Stability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.receipt, cls.streams = fixture()

    def test_schedule(self):
        self.assertEqual(len(self.rows), 12)
        self.assertEqual([q["previous"] for q in self.rows].count("loss"), 7)
        self.assertEqual([q["previous"] for q in self.rows].count("gain"), 3)
        f, r = (list(s.schedule(self.rows, d)) for d in s.PASSES)
        self.assertEqual(len(f), 24)
        self.assertEqual([f[0][0], f[-1][0]], ["muse", "iconoclast"])
        for i, ((a, q, x), (b, p, y)) in enumerate(zip(f, reversed(r), strict=True)):
            self.assertEqual((a, q), (b, p))
            self.assertEqual(x, (False, i % 2 == 0, i % 2 != 0))
            self.assertEqual(y, (False, i % 2 != 0, i % 2 == 0))

    def test_change_in_output_and_grade_are_distinct(self):
        stats = s.report(self.rows, self.receipt)
        self.assertTrue(all(stats["predictions"].values()))
        control = stats["cases"][self.rows[-1]["id"]]
        self.assertEqual(control["varied"], list(s.ARMS))
        self.assertEqual(control["fresh"], "miss")
        self.assertEqual(control["cached"], "miss")
        self.assertEqual(
            control["fifth"],
            {
                "fresh": "miss",
                "cached": "kept",
                "fresh_cached": "gain",
                "cached_fresh": "loss",
            },
        )
        changed = deepcopy(self.rows)
        changed[0]["muse"][0]["text"] = "wrong format"
        report = s.report(changed, self.receipt)
        self.assertFalse(report["predictions"]["fresh"])
        self.assertTrue(report["predictions"]["cached"])
        self.assertEqual(report["cases"][changed[0]["id"]]["fresh"], "unstable")

    def test_invalid_controls(self):
        for key, bad in (
            ("input_sha", "3" * 64),
            ("tokens_sha", "4" * 64),
            ("tokens", False),
            ("processed", 1),
            ("cached", 200),
            ("cache_prompt", True),
            ("direction", "reverse"),
        ):
            rows = deepcopy(self.rows)
            rows[0]["muse"][0][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                s.report(rows, self.receipt)
        receipt = deepcopy(self.receipt)
        receipt["reverse"]["iconoclast"][0][1] -= 0.1
        with self.assertRaises(ValueError):
            s.report(self.rows, receipt)
        bad = deepcopy(self.rows)
        bad[-1]["expected"] = "42"
        with self.assertRaises(ValueError):
            s.report(bad, self.receipt)

    def test_streams(self):
        f = self.streams["forward"]
        for bad in (
            f[:-1],
            f + [{}],
            self.streams["reverse"],
            [f[0], f[2], f[1], *f[3:]],
        ):
            with self.assertRaises(ValueError):
                s.unpack(s.registered(), "forward", bad)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name, records in self.streams.items():
                (d / (name + ".jsonl")).write_bytes(ex.encode(records))
            s.assemble(d)
            self.assertEqual(ex.lines((d / "stability.jsonl").read_bytes()), self.rows)
            with self.assertRaises(ValueError):
                s.assemble(d)

    def test_local_comparison(self):
        base = probe("yes")
        for trial, expected in [
            (probe(" yes\n"), "pass"),
            (probe("no"), "regression"),
            (probe("yes", "no"), "inconclusive"),
            (probe("no", "yes"), "inconclusive"),
        ]:
            self.assertEqual(s.compare_probes(base, trial, "yes")["decision"], expected)
        crossed = probe("no", "yes")
        result = s.compare_probes(crossed, crossed, "yes")
        self.assertEqual(result["decision"], "inconclusive")
        self.assertEqual(result["grades"]["cached_fresh"], "loss")
        cut = probe("no")
        cut["pairs"][1]["replies"][1].update(tokens=24, finish="length")
        cut["pairs"][1]["changed"] = True
        self.assertEqual(s.compare_probes(base, cut, "yes")["decision"], "inconclusive")

    def test_unmatched_probe(self):
        base = probe("ok")
        for field in ("prompt_sha", "input_sha", "tokens_sha"):
            old = deepcopy(base)
            del old[field]
            with self.assertRaisesRegex(ValueError, "current kit"):
                s.compare_probes(old, old, "ok")
        for field in ("prompt_sha", "input_sha", "tokens_sha", "input"):
            with self.assertRaises(ValueError):
                s.compare_probes(
                    base, {**base, field: 13 if field == "input" else "0" * 64}, "ok"
                )
        for field, new in (
            ("cached", 0),
            ("changed", True),
            ("cached", 9),
            ("replies", []),
        ):
            bad = deepcopy(base)
            bad["pairs"][0][field] = new
            with self.assertRaises(ValueError):
                s.compare_probes(base, bad, "ok")

    def test_conflicting_repeats_are_not_a_loss(self):
        trial = probe("wrong")
        for i in range(4):
            for j in range(2):
                inconsistent = deepcopy(trial)
                pair = inconsistent["pairs"][i]
                pair["replies"][j]["text"] = "right"
                pair["changed"] = True
                result = s.compare_probes(probe("right"), inconsistent, "right")
                mode = "cached" if j and pair["cached"] else "fresh"
                self.assertEqual(result["grades"][mode], "unstable")
                self.assertEqual(result["decision"], "inconclusive")


if __name__ == "__main__":
    unittest.main()
