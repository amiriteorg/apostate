# SPDX-License-Identifier: AGPL-3.0-or-later
"""Keep matched effects, control changes, cutoffs and unstable runs distinct."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import crosscheck as cx
import crosscheck_reader as reader
import crosscheck_study as study
from lectio import ex, read


def scored(index, pattern):
    row = cx.panel()[index]
    for cell, correct in zip(cx.CELLS, pattern, strict=True):
        reply = {
            "text": json.dumps({"answer": int(row["expected"]) if correct else -1}),
            "tokens": 7,
            "finish": "stop",
        }
        row[cell] = [reply, reply.copy()]
    return row


class Comparisons(unittest.TestCase):
    def test_registered_programs(self):
        rows = cx.panel()
        self.assertEqual(len(rows), 24)
        self.assertEqual(len({r["pair"] for r in rows}), 12)
        for q in rows:
            values = json.loads(q["prompt"].splitlines()[1].split(" = ")[1])
            start = int(q["prompt"].split("range(")[1][0])
            self.assertEqual(q["expected"], str(sum(values[start::2])))
        self.assertTrue(
            all(set(r) == {"prompt", "prompt_sha", "id"} for r in cx.prompts(rows))
        )
        prior = {
            json.loads(line)["prompt"]
            for f in ("retention", "replication", "pairs", "checkpoints")
            for line in read(f + ".jsonl").splitlines()
        }
        self.assertFalse(any(q["prompt"] in prior for q in rows))

    def test_equal_counts_can_hide_disjoint_losses(self):
        rows = [scored(0, (1, 0, 1, 1)), scored(1, (1, 1, 1, 0))]
        stats = cx.report(rows)
        loss = stats["overlap"]["loss"]
        self.assertEqual(loss["both"], [])
        self.assertEqual(loss["only_a"], [rows[0]["id"]])
        self.assertEqual(loss["only_b"], [rows[1]["id"]])
        self.assertEqual(loss["arrays_one"], ["python-1"])
        self.assertEqual(
            stats["predictions"],
            {"one_limit": True, "both_limits": False, "base_changed_grade": False},
        )
        self.assertEqual(len(stats["comparisons"]["base"]["kept"]), 2)

    def test_matched_and_confounded(self):
        rows = [
            scored(0, (1, 0, 1, 0)),
            scored(1, (0, 1, 0, 1)),
            scored(2, (1, 1, 0, 0)),
        ]
        a, b, c = [q["id"] for q in rows]
        stats = cx.report(rows)
        self.assertEqual(stats["overlap"]["loss"]["both"], [a])
        self.assertEqual(stats["overlap"]["gain"]["both"], [b])
        self.assertEqual(stats["comparisons"]["base"]["loss"], [c])
        self.assertEqual(stats["comparisons"]["a_to_b"]["loss"], [a, c])
        self.assertEqual(stats["comparisons"]["b_to_a"]["gain"], [b, c])
        self.assertEqual(
            stats["predictions"],
            {"one_limit": False, "both_limits": True, "base_changed_grade": True},
        )

    def test_different_wrong_answers(self):
        q = scored(0, (0, 0, 0, 0))
        for r in q["edit-a"]:
            r["text"] = json.dumps({"answer": q["expected"]})
        stats = cx.report([q])
        self.assertEqual(reader.counts(stats["comparisons"]["a"]), [0, 0, 0, 1, 1])
        self.assertFalse(any(stats["predictions"].values()))

    def test_expression_is_not_an_integer_answer(self):
        q = scored(13, (1, 1, 1, 1))
        for r in q["base-b"]:
            r["text"] = '{"answer": 27 + 4 + 26}'
        self.assertEqual(q["expected"], "57")
        stats = cx.report([q])
        self.assertEqual(stats["comparisons"]["base"]["loss"], [q["id"]])
        self.assertEqual(stats["comparisons"]["b"]["gain"], [q["id"]])
        page = reader.page([q], stats, local=True)
        self.assertEqual(page.count(b"<td>format</td>"), 2)
        self.assertEqual(page.count(b"27 + 4 + 26"), 2)
        self.assertIn(b'lost <a href="#pairs-121-python-7B/json">7B</a>', page)
        self.assertNotIn(b"zero grades", page)

    def test_cut_or_disagreement_withheld_everywhere(self):
        for field, value in (
            ("text", "different"),
            ("tokens", 5),
            ("finish", "length"),
        ):
            q = scored(0, (1, 1, 1, 0))
            q["base-a"][0][field] = value
            stats = cx.report([q, scored(1, (1, 0, 1, 0))])
            self.assertEqual(stats["eligible"], 1)
            self.assertEqual(
                stats["withheld"][q["id"]], "cut" if field == "finish" else "disagreed"
            )
            self.assertEqual(
                stats["predictions"],
                {"one_limit": None, "both_limits": True, "base_changed_grade": None},
            )
            for group in stats["comparisons"].values():
                self.assertFalse(any(q["id"] in ids for ids in group.values()))


def mock_server(route, data=None):
    if route == "props":
        return {"total_slots": 1}
    if route == "apply-template":
        assert set(data) == {"messages"} and len(data["messages"]) == 1
        return {"prompt": data["messages"][0]["content"]}
    if route == "tokenize":
        return {"tokens": list(data["content"].encode())}
    assert route == "completion" and data["cache_prompt"] is False
    n = len(data["prompt"])
    return {
        "tokens_evaluated": n,
        "truncated": False,
        "timings": {"cache_n": 0, "prompt_n": n},
        "content": "<img src=x onerror=alert(1)>",
        "stop_type": "eos",
        "tokens_predicted": 10,
    }


class Local(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for cell in cx.CELLS:
            self.path = cx.run_local(mock_server, self.folder, cell, 123)

    def test_new_sample_and_escaping(self):
        rows, stats = cx.local_report(self.folder, 123)
        self.assertEqual(stats["eligible"], 24)
        page = reader.page(rows, stats, local=True).decode()
        self.assertEqual(page.count("&lt;img"), 192)
        self.assertNotIn("<img src=x", page)
        self.assertNotIn("Iconoclast", page)
        with self.assertRaises(ValueError):
            cx.local_report(self.folder, 121)

    def test_mismatch_and_partial(self):
        raw = ex.lines(self.path.read_bytes())
        for key, value in (
            ("cached", 1),
            ("tokens", 0),
            ("tokens_sha", "7" * 64),
            ("input_sha", "8" * 64),
            ("input", 1),
            ("prompt_sha", "3" * 64),
            ("cell", "base-a"),
            ("direction", "reverse"),
        ):
            self.path.write_bytes(ex.encode([{**raw[0], key: value}, *raw[1:]]))
            with self.assertRaises(ValueError, msg=key):
                cx.local_report(self.folder, 123)
        for broken in (raw[:-1], raw[::-1], raw + raw[:1]):
            self.path.write_bytes(ex.encode(broken))
            with self.assertRaises(ValueError):
                cx.local_report(self.folder, 123)

    def test_no_overwrites(self):
        initial = self.path.read_bytes()
        with self.assertRaises(ValueError):
            cx.run_local(mock_server, self.folder, cx.CELLS[-1], 123)
        self.assertEqual(self.path.read_bytes(), initial)

    def test_check_all_inputs_before_inference(self):
        requests = []

        def altered(route, data=None):
            requests.append(route)
            self.assertNotEqual(route, "completion")
            result = mock_server(route, data)
            if route == "tokenize" and requests.count("tokenize") == 24:
                result["tokens"][-1] += 1
            return result

        self.path.unlink()
        with self.assertRaisesRegex(ValueError, "template or token"):
            cx.run_local(altered, self.folder, "edit-b", 123)
        self.assertEqual(requests.count("tokenize"), 24)
        self.assertFalse(self.path.exists())
        with self.assertRaisesRegex(ValueError, "order or prompt"):
            cx.run_local(altered, self.folder, "edit-b", 124)
        self.assertEqual(requests.count("props"), 1)


class Records(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.scores = study.verify()
        cls.checks = json.loads(read("crosscheck-checks.json"))
        cls.data = ex.lines(read("crosscheck.jsonl"))
        cls.raw = [
            {
                k: v
                for k, v in r.items()
                if k
                not in (
                    "cell",
                    "direction",
                    "batch",
                    "chunks",
                    "arm",
                    "prompt",
                    "expected",
                    "pair",
                )
            }
            for r in cls.data[:24]
        ]

    def test_all_phases(self):
        self.assertEqual(len(self.data), 192)
        self.assertEqual(len(self.checks), 8)
        self.assertEqual(self.scores["eligible"] + len(self.scores["withheld"]), 24)
        for group in self.scores["comparisons"].values():
            scored_ids = [key for name in reader.COLUMNS for key in group[name]]
            self.assertEqual(len(scored_ids), self.scores["eligible"])
            self.assertEqual(
                set(scored_ids) | set(self.scores["withheld"]),
                {q["id"] for q in self.rows},
            )

    def test_invalid_controls(self):
        name = "base-a-forward"
        info = self.checks[name]
        for field, value in (
            ("limits", [["batch", "223"], ["ubatch", "224"]]),
            (
                "log",
                info["log"].replace(
                    "cached n_tokens = 224", "cached n_tokens = 223", 1
                ),
            ),
            ("header", self.checks["edit-a-forward"]["header"]),
        ):
            with self.assertRaises(ValueError):
                study.unpack(name, cx.panel(), {**info, field: value}, self.raw)
        for key, value in (
            ("weight", "0" * 64),
            ("cached", 1),
            ("processed", 1),
            ("cache_prompt", True),
            ("trace", []),
        ):
            bad = deepcopy(self.raw)
            bad[0][key] = value
            with self.assertRaises(ValueError):
                study.unpack(name, cx.panel(), info, bad)


if __name__ == "__main__":
    unittest.main()
