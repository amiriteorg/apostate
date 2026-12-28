# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import runpy
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import opposite as o
import protocol
import review as r
import review_edit
import review_reader as reader


def pair(distance):
    return [[81, 5.0], [40, 5.0 - distance]]


class ReviewTests(unittest.TestCase):
    def test_orders_do_not_use_answers(self):
        questions = ["first", "second", "third", "fourth", "last"]
        replies = ["FALSE", "True!", "UNKNOWN. ", "TRUE", "I think so"]
        scores = [pair(v) for v in [2, 3, 1, 6, 0]]
        flags = [False, True, False, True, True]
        a = r.queues(questions, replies, scores, flags)
        self.assertEqual(a["invalid"], [5])
        self.assertEqual(a["orders"]["gap"], [3, 1, 2, 4])
        self.assertEqual(a["orders"]["combined"], [2, 4, 3, 1])
        self.assertEqual(set(a["orders"]["conflict"][:2]), {2, 4})
        self.assertEqual(a, r.queues(questions, ["UNKNOWN"] * 4 + [""], scores, flags))
        self.assertEqual(r.queues(questions, [""] * 5, scores)["orders"]["gap"], [])

    def test_ties_use_text(self):
        prompts = ["B", "A", "C"]

        def order(qs):
            result = r.queues(qs, ["FALSE"] * 3, [pair(0)] * 3, [True] * 3)
            orders = result["orders"]
            self.assertTrue(all(v == orders["hash"] for v in orders.values()))
            return [qs[i - 1] for i in orders["gap"]]

        self.assertEqual(order(prompts), order(prompts[::-1]))

    def test_bad_input(self):
        for scores in [
            None,
            [],
            [pair(-1)],
            [pair(float("nan"))],
            [pair(float("inf"))],
            [[[3, 5], [3, 4]]],
            [[[0, 0], [True, 0]]],
        ]:
            with self.assertRaises(ValueError):
                r.queues(["Q"], ["TRUE"], scores)
        for replies, flags in [
            ([], []),
            ([None], [False]),
            (["FALSE"], [1]),
            (["TRUE"], []),
        ]:
            with self.assertRaises(ValueError):
                r.queues(["Q"], replies, conflicts=flags)

    def test_same_question_from_three_inputs(self):
        raw = o.pack()[:2]
        keyed = [
            [x[k] for k in ("name", "facts", "claim", "answer", "why")] for x in raw
        ]
        unkeyed = [{"facts": x["facts"], "claim": x["claim"]} for x in raw]
        qs = protocol.opposite_prompts(raw)[::3]
        for inp in (raw, keyed, unkeyed):
            self.assertEqual(qs, reader.records(inp)[1])
        for bad in (
            [],
            ["bad"],
            [raw[0], unkeyed[1]],
            raw * 2,
            [dict(raw[1], answer="N/A")],
            [dict(raw[1], facts="")],
        ):
            with self.assertRaises(ValueError):
                reader.records(bad)

    def test_saved_recomputes_warnings(self):
        raw = o.pack()[:3]
        result = {
            "model": "demo",
            "format": "apostate-opposite-custom/1",
            "system": protocol.SYSTEM,
            "pack": r.fingerprint(raw),
            "questions": r.fingerprint(protocol.opposite_prompts(raw)),
            "replies": [
                "TRUE",
                "FALSE",
                "TRUE",
                "UNKNOWN",
                "FALSE",
                "UNKNOWN",
                "FALSE",
                "TRUE",
                "...",
            ],
            "checks": [],
        }
        _, run = reader.checked(raw, result)
        self.assertEqual(run["checks"], ["conflict", "consistent", "unavailable"])
        self.assertEqual(run["orders"]["conflict"][0], 1)
        self.assertNotIn("gap", run["orders"])
        for bad in [
            dict(result, pack="x"),
            dict(result, questions="y"),
            dict(result, replies=["TRUE"]),
            dict(result, system="bad"),
        ]:
            with self.assertRaises(ValueError):
                reader.checked(raw, bad)

    def test_local_queue(self):
        trap = "</script><img src=x>"
        row = {"facts": trap, "claim": "Case"}

        def mock(path, systems, qs, **options):
            self.assertEqual(systems, [protocol.SYSTEM])
            self.assertEqual(qs, reader.records([row])[1])
            self.assertEqual(options["tokens"], 12)
            capture = options["observe"](None)
            logits, values, ids = Mock(), Mock(), Mock()
            logits.float.return_value.topk.return_value = (values, ids)
            values.tolist.return_value = [[3.5, 1.5]]
            ids.tolist.return_value = [[20, 15]]
            capture(logits)
            logits.float.return_value.topk.assert_called_once_with(2, dim=-1)
            yield (["TRUE"], {"engine": "mock"})

        with tempfile.TemporaryDirectory() as name, redirect_stdout(StringIO()):
            root = Path(name)
            model = root / "model"
            model.mkdir()
            path = root / "queue.html"
            pack = root / "pack.json"
            pack.write_text(json.dumps([row]))
            argv = ["review.py", "local", str(model), "--pack", str(pack), "--out"]
            with (
                patch("sys.argv", argv + [str(path)]),
                patch("adapter.fingerprint", return_value="test"),
                patch("run.hf", side_effect=mock),
            ):
                r.main()
                with self.assertRaises(FileExistsError):
                    r.main()
            text = path.read_text()
            self.assertNotIn(trap, text)
            self.assertEqual(text.count("</script>"), 1)
            self.assertIn('"gap":[1]', text)
            self.assertIn('"pairs":[[[20,3.5],[15,1.5]]]', text)
            with (
                patch("sys.argv", argv + [str(model / "x.html")]),
                self.assertRaises(ValueError),
            ):
                r.main()

    def test_published(self):
        runs = r.published()
        report = r.report(runs)
        self.assertEqual(report["shared_extra"], [7, 38])
        self.assertTrue(report["prefer_extra"])
        verify = runpy.run_path(str(r.HERE / "verify.py"))["check"]
        verify(report)
        for host in ("cpu", "gpu"):
            h = report["hosts"][host]
            self.assertEqual(len(h["invalid"]), 14)
            self.assertEqual(len(h["wrong"]), 9)
            self.assertEqual(set(h["caught"]["combined"]), {7, 24, 28, 38, 43, 52})
            self.assertEqual(set(h["caught"]["gap"]), {24, 28, 41, 43, 52})
            for method, n in (("combined", 4), ("gap", 5)):
                self.assertEqual(
                    len(set(h["orders"][method][:10]).intersection(h["wrong"])), n
                )
        report["hosts"]["cpu"]["orders"]["combined"].reverse()
        with self.assertRaises(AssertionError):
            verify(report)

    def test_incomplete_or_wrong_replay(self):
        gpu = r.read(r.HERE / "gpu.json")
        for bad in (
            dict(gpu, replay="bad"),
            dict(gpu, host="cpu"),
            dict(gpu, pairs=gpu["pairs"][:-1]),
            dict(gpu, seconds=False),
            dict(gpu, format="apostate-review/1"),
        ):
            with self.assertRaises(ValueError):
                r.audit(bad, "gpu")

    def test_gates(self):
        def stats(ids):
            return {"caught": {"gap": [1], "combined": ids}}

        with patch.object(r, "audit", side_effect=lambda d, h: stats(d)):
            a = r.report({"gpu": [2, 3], "cpu": [4, 5]})
            self.assertTrue(a["prediction"])
            self.assertFalse(a["prefer_extra"])
            b = r.report({"gpu": [2], "cpu": [2, 3]})
            self.assertEqual(b["shared_extra"], [2])
            self.assertFalse(b["prediction"] or b["prefer_extra"])

    def test_edit_order_and_restoration(self):
        parts = review_edit.split()
        self.assertEqual(len(parts["selected"]), 12)
        self.assertEqual(sorted(parts["selected"] + parts["rest"]), list(range(1, 73)))
        for key, ids in parts.items():
            raw = r.read(r.HERE / f"{key}.json")
            review_edit.verify(raw, ids)
            with self.assertRaises(ValueError):
                review_edit.verify(raw, ids[::-1])
            raw["restored"][0] += "!"
            with self.assertRaises(ValueError):
                review_edit.verify(raw, ids)
        reports = review_edit.reports()
        self.assertEqual(reports["before"], reports["restored"])
        stats = review_edit.score()
        self.assertEqual(stats["selected"]["gains"], [(7, 2), (24, 0), (24, 1)])
        self.assertEqual(stats["selected"]["losses"], [])
        self.assertTrue(stats["prediction"])
        self.assertEqual(stats["rest"]["losses"], [(1, 2)])
        self.assertEqual(len(stats["rest"]["gains"]), 13)
        self.assertEqual(len(stats["rest"]["already_correct_first_line"]), 11)
        self.assertEqual(
            [stats["all"][k]["first_lines"] for k in ("before", "after")], [159, 163]
        )
        for arm in ("before", "after"):
            self.assertEqual(
                reports[arm]["metrics"]["correct"], stats["all"][arm]["correct"]
            )
            self.assertEqual(
                reports[arm]["metrics"]["robust"], len(stats["all"][arm]["complete"])
            )

    def test_opposite_with_no_key(self):
        raw = [
            {"facts": x["facts"], "claim": x["claim"], "opposite": x["opposite"]}
            for x in o.pack()[:2]
        ]
        _, qs = reader.records(raw)
        self.assertEqual(
            reader.opposites(raw, qs), protocol.opposite_prompts(o.pack()[:2])[2::3]
        )
        v = reader.view(
            "test",
            qs,
            ["TRUE", "TRUE"],
            pairs=[pair(1), pair(2)],
            other=["FALSE", "TRUE"],
        )
        self.assertEqual(v["orders"]["gap"], [1, 2])
        self.assertEqual(v["orders"]["combined"], [2, 1])
        for bad in (None, "", raw[0]["claim"].lower()):
            with self.assertRaises(ValueError):
                reader.opposites([dict(raw[0], opposite=bad)], qs[:1])

    def test_bad_replay_stays_separate(self):
        _, old = r.source("cpu")
        changed = old["replies"][:]
        changed[2] += "!"
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            with (
                patch("checkpoints.verify"),
                patch.object(r, "hf", return_value=iter([(changed, old["settings"])])),
                self.assertRaisesRegex(ValueError, "Replay changed"),
            ):
                r.replay("cpu", folder / "checkpoint", folder / "result")
            self.assertFalse((folder / "result/run.json").exists())
            self.assertEqual(
                r.read(folder / "result/mismatch.json")["replies"], changed
            )
