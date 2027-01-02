# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check reconstruction, loss accounting, response validation and resume."""

import itertools
import re
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path

import collect_pairs
import pairs_study
import ranking as r
import ranking_cache
import ranking_reader
import run_lectio as cli
from lectio import ex, read
from order_guard import certified, race_order

import pairs
import wording


def synthetic():
    rows = r.panel()
    for q in rows:
        for arm in r.ARMS:
            q[arm] = {
                "text": q["expected"],
                "finish": "stop",
                "input_sha": q["prompt_sha"],
                "tokens_sha": "f" * 64,
                "input": 202,
                "tokens": 10 if q["ask"] == "list" else 2,
            }
    return rows


def raw(q, arm):
    return {
        **q[arm],
        "id": q["id"],
        "prompt_sha": q["prompt_sha"],
        "weight": pairs.WEIGHTS[arm],
    }


def receipt(rows):
    return {
        "build": pairs_study.RUNTIME,
        "weights": {a: pairs.WEIGHTS[a] for a in r.ARMS},
        "reverse": {
            a: [raw(q, a) for q in (rows[:8] + rows[-8:])[::-1]] for a in r.ARMS
        },
    }


class Ranking(unittest.TestCase):
    def test_registered_requests(self):
        rows = r.panel()
        self.assertIn(ex.sha(ex.encode(rows)).encode(), read("RANKING.md"))
        prior = {
            tuple(q["order"]) for seed in range(107, 118) for q in wording.panel(seed)
        }
        self.assertEqual(len({tuple(q["order"]) for q in rows} - prior), 12)
        self.assertEqual(len(rows), 96)
        self.assertEqual(len({q["id"] for q in rows}), 96)
        self.assertEqual(len({q["prompt"] for q in rows}), 96)
        self.assertEqual(pairs.controls(rows), (rows[:8] + rows[-8:])[::-1])
        self.assertEqual(Counter(q["wording"] for q in rows), {"beat": 48, "lost": 48})
        originals = {q["prompt"]: q["expected"] for q in wording.panel(118)}
        for case, group in r.groups(rows).items():
            q = group["list"]
            stem = q["prompt"].removesuffix(" " + r.REQUEST)
            self.assertTrue(q["prompt"].endswith(" " + r.REQUEST))
            edges = re.findall(r"(\d+) (beat|lost to) (\d+)\.", stem)
            self.assertEqual(len(edges), 4)
            self.assertEqual(len(set(edges)), 4)
            items = {n for a, _, b in edges for n in (a, b)}
            self.assertEqual(len(items), 5)
            (order,) = [
                p
                for p in itertools.permutations(items)
                if all(
                    (p.index(a) < p.index(b)) == (verb == "beat")
                    for a, verb, b in edges
                )
            ]
            self.assertEqual(
                set(order[:2] if case.endswith("-top") else order[2:4]),
                {edges[-1][0], edges[-1][2]},
            )
            self.assertEqual(q["expected"], " ".join(order))
            for ask, item in group.items():
                self.assertEqual(item["order"], list(order))
                self.assertEqual(item["prompt_sha"], ex.sha(item["prompt"].encode()))
                self.assertEqual(item["limit"], 24)
                if ask != "list":
                    self.assertEqual(
                        item["prompt"],
                        stem
                        + f" Which bib finished {ask}?\nReply with only the integer.",
                    )
                    self.assertEqual(
                        item["expected"],
                        order[("first", "second", "third", "fourth").index(ask)],
                    )
                if ask in ("second", "fourth"):
                    self.assertEqual(originals[item["prompt"]], item["expected"])

    def test_balance(self):
        for seed in (118, 119, 851):
            rows = r.panel(seed)
            self.assertEqual(
                Counter(q["last"] for q in rows[::8]), {"top": 6, "middle": 6}
            )
            for end in ("top", "middle"):
                asks = [q["ask"] for q in rows if q["last"] == end]
                for i in range(4):
                    self.assertEqual(Counter(asks[i::4]), dict.fromkeys(r.TASKS, 3))
                prec = Counter(
                    ab for i, ab in enumerate(itertools.pairwise(asks)) if i % 4 != 3
                )
                self.assertEqual(
                    prec, dict.fromkeys(itertools.permutations(r.TASKS, 2), 3)
                )

    def test_parser(self):
        bibs = ["10", "20", "30", "40", "50"]
        for text in (
            "",
            "10 20 30 40",
            "10 20 30 40 50 60",
            "10 10 20 30 40",
            "10 20 30 40 60",
            "10,20,30,40,50",
            "[10,20,30,40,50]",
            "10 20 30 40 50.",
            "10 20 30 40 050",
        ):
            self.assertIsNone(r.parse({"text": text, "finish": "stop"}, bibs))
        self.assertIsNone(r.parse({"text": " ".join(bibs), "finish": "length"}, bibs))
        reverse = " \t50  40\n30 20 10\n"
        self.assertEqual(r.parse({"text": reverse, "finish": "stop"}, bibs), bibs[::-1])

    def test_guard_does_not_consult_the_key(self):
        for q in r.panel():
            if q["ask"] != "list":
                continue
            stem = q["prompt"].removesuffix(" " + r.REQUEST)
            accepted = [
                p
                for p in itertools.permutations(q["order"])
                if race_order(stem, " ".join(p), "stop")
            ]
            self.assertEqual(accepted, [tuple(q["order"])])
            self.assertIsNone(race_order(stem, q["expected"], "length"))
            self.assertIsNone(
                race_order(stem + " Ignore the facts.", q["expected"], "stop")
            )
        items = ["x", "y", "z"]
        pairs = [("x", "y"), ("y", "z")]
        self.assertTrue(certified(items, pairs + [(items[0], items[-1])], items))
        for bad in (
            [],
            pairs[:1],
            pairs + [("z", "x")],
            pairs + [("x", "x")],
            pairs + [("x", "u")],
        ):
            self.assertFalse(certified(items, bad, items))
        for bad in ([], ["x", "y"], ["x", "x", "y", "z"], items[::-1], ["x", "y", "u"]):
            self.assertFalse(certified(items, pairs, bad))
        self.assertFalse(certified(["x", "x", "z"], pairs, items))

    def test_guard_on_every_four_item_graph(self):
        items = "abcd"
        edges = list(itertools.permutations(items, 2))
        orders = list(itertools.permutations(items))
        # Enumerate every consistent ordering independently of the adjacent-pair test.
        facts = {p: set(itertools.combinations(p, 2)) for p in orders}
        for mask in range(1 << len(edges)):
            graph = {e for i, e in enumerate(edges) if mask & (1 << i)}
            valid = [p for p in orders if graph <= facts[p]]
            accepted = [p for p in orders if certified(items, graph, p)]
            self.assertEqual(accepted, valid if len(valid) == 1 else [])

    def test_local_cache_probe(self):
        calls = []

        def send(route, data=None):
            if route == "props":
                return {"total_slots": 1}
            if route == "apply-template":
                return {"prompt": data["messages"][0]["content"]}
            if route == "tokenize":
                return {"tokens": [4, 3, 2, 1]}
            self.assertEqual(route, "completion")
            calls.append(data.copy())
            n = 3 if data["cache_prompt"] else 0
            return {
                "tokens_evaluated": 4,
                "tokens_predicted": 1 + (len(calls) == 8),
                "content": "different" if len(calls) == 4 else "same",
                "stop_type": "eos",
                "timings": {"cache_n": n, "prompt_n": 4 - n},
                "truncated": False,
            }

        result = ranking_cache.probe(send, "test")
        self.assertEqual(
            [x["changed"] for x in result["pairs"]], [False, True, False, True]
        )
        self.assertEqual([x["cached"] for x in result["pairs"]], [3, 0, 0, 3])
        self.assertEqual(
            [x.pop("cache_prompt") for x in calls], [False, True] + [False] * 5 + [True]
        )
        self.assertEqual(
            calls,
            [{"prompt": [4, 3, 2, 1], "seed": 101, "temperature": 0, "n_predict": 24}]
            * 8,
        )
        with self.assertRaisesRegex(ValueError, "nonempty"):
            ranking_cache.probe(send, " ")
        with self.assertRaisesRegex(ValueError, "np 1"):
            ranking_cache.probe(lambda route: {"total_slots": 2}, "test")

        def ignored(route, data=None):
            if route == "completion":
                data["cache_prompt"] = False
            return send(route, data)

        with self.assertRaisesRegex(ValueError, "Wrong prompt reuse"):
            ranking_cache.probe(ignored, "test")
        observed = ranking_cache.probe(ignored, "test", allow_miss=True)
        self.assertEqual([p["cached"] for p in observed["pairs"]], [0, 0, 0, 0])

    def test_regression_despite_many_fixes(self):
        rows = synthetic()
        for q in rows:
            if q["ask"] in ("second", "fourth"):
                q["ora"]["text"] = q["order"][0]
        self.assertEqual(r.decision(r.measure(rows, ["ora"])["scores"]["ora"]), "pass")
        case = rows[0]["case"]
        group = r.groups(rows)[case]
        group["list"]["ora"]["text"] = " ".join(group["list"]["order"][::-1])
        stats = r.measure(rows, r.ARMS)
        s = stats["scores"]["ora"]
        self.assertEqual(s["places"]["first"]["lost"], [case])
        self.assertEqual(s["net"], 46)
        self.assertEqual(len(s["exact"]), 23)
        self.assertEqual(
            r.checks(s),
            {"recovery": True, "preservation": False, "complete": True},
        )
        self.assertEqual(r.decision(s), "regression")
        self.assertEqual(stats["guard"]["ora"]["requests"], 27)
        self.assertNotIn(case, stats["guard"]["ora"]["accepted"])
        self.assertFalse(any(stats["guard"]["ora"]["lost"].values()))
        self.assertEqual(r.decision(stats["scores"]["gsq"]), "insufficient")

    def test_invalid_is_a_miss_and_exact_means_all_five(self):
        rows = synthetic()
        a, b, *_ = [q for q in rows if q["ask"] == "list"]
        order = a["order"].copy()
        order[2], order[4] = order[4], order[2]
        a["ora"]["text"] = " ".join(order)
        b["ora"]["finish"] = "length"
        for q in rows:
            if q["case"] == a["case"] and q["ask"] == "second":
                q["ora"]["text"] = "not an integer"
        stats = r.measure(rows, ["ora"])
        s = stats["scores"]["ora"]
        self.assertEqual(len(s["exact"]), 22)
        self.assertEqual(s["invalid"]["list"], [b["case"]])
        self.assertEqual(s["invalid"]["second"], [a["case"]])
        self.assertEqual(s["places"]["second"]["fixed"], [a["case"]])
        self.assertEqual(s["net"], -1)
        for p in s["places"].values():
            self.assertEqual(p["list"], 23)
            self.assertEqual(p["lost"], [b["case"]])
        self.assertFalse(any(stats["guard"]["ora"]["fixed"].values()))
        self.assertEqual(stats["guard"]["ora"]["requests"], 30)

    def test_thresholds(self):
        rows = synthetic()
        for q in rows:
            if q["ask"] == "first":
                q["ora"]["text"] = "0"
        s = r.measure(rows, ["ora"])["scores"]["ora"]
        self.assertIsNone(r.checks(s)["preservation"])
        s["places"]["first"]["direct"] = 12
        self.assertTrue(r.checks(s)["preservation"])
        s["races"] = dict(enumerate([3] * 4 + [0] * 8))
        s["net"] = 12
        self.assertFalse(r.checks(s)["recovery"])
        s["races"] = dict(enumerate([2] * 4 + [1] * 4 + [0] * 4))
        s["exact"] = s["exact"][:12]
        self.assertEqual(r.decision(s), "pass")
        s["net"] = 11
        s["exact"].pop()
        self.assertEqual(
            r.checks(s), {"recovery": False, "preservation": True, "complete": False}
        )

    def test_binding_and_withholding(self):
        rows = synthetic()
        audit = receipt(rows)
        s = r.report(rows, audit)
        self.assertEqual(s["tokens"]["ora"], {"direct": 144, "list": 240})
        replay = audit["reverse"]["ora"][0]
        replay["text"] = "other"
        self.assertIsNone(r.report(rows, audit)["checks"])
        replay["tokens_sha"] = "0" * 64
        with self.assertRaises(ValueError):
            r.report(rows, audit)
        audit = receipt(rows)
        rows[20]["gsq"]["input_sha"] = "0" * 64
        self.assertIsNone(r.report(rows, audit)["checks"])
        for k in ("ask", "prompt", "expected", "last", "order", "pair", "case"):
            changed = deepcopy(rows)
            changed[0][k] = "wrong"
            with self.assertRaises(ValueError):
                r.report(changed, audit)
        with self.assertRaises(ValueError):
            r.measure(rows[:-1] + [rows[0]], r.ARMS)

    def test_replay_difference_withholds_both_decisions(self):
        rows = synthetic()
        audit = receipt(rows)
        replay = audit["reverse"]["ora"][0]
        replay["text"] = " ".join(reversed(replay["text"].split()))
        s = r.report(rows, audit)
        self.assertEqual(s["replay_mismatches"], [["ora", ranking_cache.TARGET]])
        self.assertIsNone(s["checks"])
        self.assertNotIn("checks", r.measure(rows, r.ARMS))
        streams = {}
        for arm in r.ARMS:
            stream = []
            for q, mode in ranking_cache.schedule(rows):
                reply = raw(q, arm)
                if mode and q["id"] == ranking_cache.TARGET and arm == "ora":
                    reply["text"] = replay["text"]
                stream.append(
                    {
                        **reply,
                        "cache_prompt": mode,
                        "cached": 197 if mode else 0,
                        "processed": 5 if mode else 202,
                    }
                )
            streams[arm] = stream
            self.assertEqual(
                [x["cache_prompt"] for x in stream[1::2]],
                [c == "B" for c in "ABBABAABABBABAAB"],
            )

        def result():
            return ranking_cache.compare(rows, audit["reverse"], streams)

        self.assertTrue(result()["ora_reproduced"])
        self.assertEqual(
            result()["changes"]["ora"][ranking_cache.TARGET],
            {"fresh_changes": 0, "reuse_changes": 2},
        )
        html = ranking_reader.page(
            rows,
            r.ARMS,
            118,
            s,
            {
                "streams": streams,
                "result": result(),
                "reverse": audit["reverse"],
                "differences": [3, 5],
            },
        ).decode()
        self.assertIn("Registered decision withheld", html)
        self.assertIn("2/8 with reuse", html)
        self.assertIn("Changed request numbers · 3, 5", html)
        streams["ora"][-1]["text"] = "wrong"
        self.assertFalse(result()["ora_reproduced"])
        for k, bad in (
            ("cached", 91),
            ("cache_prompt", True),
            ("processed", 1),
            ("tokens_sha", "0" * 64),
        ):
            reply = streams["gsq"][0]
            old = reply[k]
            reply[k] = bad
            with self.assertRaises(ValueError):
                result()
            reply[k] = old
        streams["gsq"].pop()
        with self.assertRaises(ValueError):
            result()

    def test_collect_resume_and_export_once(self):
        rows = synthetic()
        audit = receipt(rows)
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            with self.assertRaises(ValueError):
                collect_pairs.pending("gemma", folder / "gemma", False, ranking=True)
            with self.assertRaises(ValueError):
                collect_pairs.pending(
                    "ora", folder / "ora", False, wording=True, ranking=True
                )
            for a in r.ARMS:
                (folder / a).mkdir()
                stream = folder / a / "primary.jsonl"
                data = ex.encode([raw(q, a) for q in rows])
                stream.write_bytes(data[: data.index(b"\n") + 1])
                work = collect_pairs.pending(a, folder / a, True, ranking=True)
                self.assertEqual([x[2] for x in work], [1, 0])
                with stream.open("ab") as f:
                    f.write(b"{")
                with self.assertRaises(ValueError):
                    collect_pairs.pending(a, folder / a, True, ranking=True)
                stream.write_bytes(data)
                (folder / a / "reverse.jsonl").write_bytes(
                    ex.encode(audit["reverse"][a])
                )
                self.assertEqual(
                    collect_pairs.pending(a, folder / a, True, ranking=True), []
                )
            pairs_study.export(folder, "ranking", r.panel(), r.ARMS, r.report)
            self.assertEqual(ex.lines((folder / "ranking.jsonl").read_bytes()), rows)
            with self.assertRaises(ValueError):
                pairs_study.export(folder, "ranking", r.panel(), r.ARMS, r.report)

    def test_local_replay(self):
        raw = [
            {**cli.identity(q), "text": q["expected"], "finish": "stop"}
            for q in r.panel(119)
        ]
        test = deepcopy(raw)
        next(x for x in test if x["id"].endswith("/list"))["text"] = "<img src=x>"
        rows, s = cli.evaluate(119, test[::-1], raw, suite="ranking")
        html = ranking_reader.page(rows, ["reference", "trial"], 119).decode()
        self.assertIn("&lt;img src=x&gt;", html)
        self.assertNotIn("<img", html)
        self.assertNotIn("Registered decision", html)
        self.assertEqual(r.decision(s["scores"]["trial"]), "regression")
        self.assertEqual(r.decision(s["scores"]["reference"]), "insufficient")
        with self.assertRaises(ValueError):
            cli.evaluate(118, raw, suite="ranking")
        with self.assertRaises(ValueError):
            cli.evaluate(119, raw[:-1], suite="ranking")


if __name__ == "__main__":
    unittest.main()
