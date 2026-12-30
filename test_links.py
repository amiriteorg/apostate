# SPDX-License-Identifier: AGPL-3.0-or-later
import copy
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import commercial
import hub_dataset
import link_check as check
import link_report as report
import link_study as study
import links
import names
import roster
from rerank import fingerprint, read
from research.links import verify


class Pairs(unittest.TestCase):
    def test_registration(self):
        pins = read(links.HERE / "inputs.json")
        self.assertEqual(
            fingerprint(pins),
            "ef750d6535339b9b12ead8dd751866884927af1778b0d1f079c0673e45ffbe13",
        )
        self.assertEqual(fingerprint(links.groups()), pins["sets"]["groups"])
        self.assertEqual(links.practice("plain"), names.practice())
        a, b = (links.practice(x) for x in ("listed", "alias"))
        for k in links.METHODS:
            self.assertEqual(fingerprint(links.practice(k)), pins["sets"][k])
        for (u, y), (v, z) in zip(a, b, strict=True):
            self.assertEqual(y, z)
            self.assertEqual(u.split("\nClaim: ")[0], v.split("\nClaim: ")[0])
            self.assertEqual(
                sum(m != n for m, n in zip(u.split(), v.split(), strict=True)), 1
            )
        cases = read(links.HERE / "cases.json")
        self.assertEqual(len(set(links.PEOPLE)), 24)
        self.assertEqual(len({c[0] for c in cases}), 24)
        for k in ("cases", "practice"):
            prior = read(names.HERE / (k + ".json"))
            self.assertFalse(set(links.PEOPLE) & {n for c in prior for n in c["names"]})
            self.assertFalse({c[0] for c in cases} & {c["topic"] for c in prior})
        rows = links.examples()
        self.assertEqual(len({q for v in rows.values() for q, _ in v}), 288)
        for v in rows.values():
            self.assertEqual(Counter(k for _, k in v), dict.fromkeys(names.LABELS, 8))
        for i, c in enumerate(cases):
            for j, keys in enumerate(links.PAIRS):
                pair = list(links.records(i, j, c))
                self.assertEqual(pair[0]["entries"], pair[1]["entries"])
                self.assertEqual(pair[0]["left"], pair[1]["left"])
                self.assertNotEqual(pair[0]["right"], pair[1]["right"])
                for side, r, k in zip(
                    ("first", "second"),
                    pair,
                    keys[::-1] if i // 6 % 2 else keys,
                    strict=True,
                ):
                    self.assertEqual(set(roster.exact(r).values()), {k})
                    self.assertEqual(rows[links.column(i, j, side)][i][1], k)

    def test_join(self):
        def half(side, idx):
            keys = study.subset(links.groups(), side)
            return {
                **study.identity("cpu"),
                "side": side,
                "inputs": dict.fromkeys(keys, idx),
                "runs": {k: {col: [0] * 24 for col in keys} for k in study.PHASES},
                "answers": [{"ids": [idx]}],
            }

        a, b = half("first", 1), half("second", 2)
        d = study.combine(a, b)
        self.assertEqual(list(d["inputs"]), list(links.groups()))
        for s in d["runs"].values():
            self.assertEqual(s["numbers"], [0] * 24)
            self.assertEqual(s["skills"], [1] * 24)
        for other in (
            a,
            {**b, "questions": "bad"},
            {**b, "runs": {}},
            {**b, "inputs": {}},
        ):
            with self.assertRaises(ValueError):
                study.combine(a, other)


class Scores(unittest.TestCase):
    def test_constant_and_changed(self):
        def answers(fn):
            return {
                k: [{"text": fn(key), "limited": False} for _, key in rows]
                for k, rows in links.examples().items()
            }

        good = answers(lambda key: key)
        runs = {"original": answers(lambda _: "YES"), "alias": good}
        s = report.score(runs)
        self.assertEqual(len(s["original"]["correct"]), 96)
        self.assertEqual(len(s["original"]["same"]), 24)
        self.assertEqual(len(s["original"]["missed_change"]), 72)
        self.assertFalse(s["original"]["change"])
        self.assertEqual(len(s["alias"]["complete"]), 24)
        self.assertEqual(len(s["alias"]["change"]), 72)
        self.assertEqual(len(s["alias"]["same"]), 72)
        runs["alias"] = {
            k.replace("first", "temp")
            .replace("second", "first")
            .replace("temp", "second"): v
            for k, v in good.items()
        }
        s = report.score(runs)["alias"]
        self.assertFalse(s["change"])
        self.assertFalse(s["missed_change"])
        self.assertEqual(len(s["same"]), 72)

    def test_shuffled_and_cutoff(self):
        self.assertEqual(
            hub_dataset.render("links"),
            (hub_dataset.DESTINATION / "links.jsonl").read_bytes(),
        )
        items = list(check.examples(4))
        self.assertEqual(len(items), 12)
        self.assertEqual(len({x["pair_id"] for x in items}), 6)
        self.assertEqual({x["case_id"] for x in items}, {"links-04"})
        self.assertTrue(
            all(
                set(json.loads(v)) == {"id", "system", "prompt"}
                for v in check.export(items).splitlines()
            )
        )
        rows = [
            {"id": x["id"], "reply": x["expected"], "limited": False} for x in items
        ]
        rows[0]["limited"] = True
        rows[1]["reply"] = "</script><img src=x>"
        with tempfile.TemporaryDirectory() as work, redirect_stdout(StringIO()):
            path = Path(work) / "replies.jsonl"
            out = Path(work) / "results"
            args = ["--topic", "4", "--replies", str(path), "--out", str(out)]

            def write(data):
                path.write_text("".join(json.dumps(x) + "\n" for x in reversed(data)))

            for invalid in [
                rows[:-1],
                rows + [rows[0]],
                [{**rows[0], "limited": 1}, *rows[1:]],
            ]:
                write(invalid)
                with self.assertRaises(ValueError):
                    check.main(args)
                self.assertFalse(out.exists())
            write(rows)
            self.assertEqual(check.main(args), 0)
            s = read(out / "scores.json")["pairs"]["original"]
            self.assertEqual(s["invalid"], ["first-1-4", "second-1-4"])
            self.assertEqual(len(s["correct"]), 10)
            self.assertNotIn("<img", (out / "index.html").read_text())
            self.assertEqual(s["complete"], [])
            with self.assertRaises(FileExistsError):
                check.main(args)

    def test_lost_half(self):
        run = report.load("gpu")
        scores = report.host_result("gpu")
        row = scores["pairs"]["alias"]
        self.assertEqual(row["hidden_losses"], ["second-6-4"])
        self.assertTrue(
            all(not v["losses"] for v in scores["comparison"]["original"].values())
        )
        self.assertIn("lost correct answers on questions", scores["failures"])
        self.assertEqual(len(row["change"]), 28)
        self.assertEqual(len(row["same"]), 56)
        self.assertFalse(any(scores["checks"].values()))
        verify.check("gpu", scores, set())
        for field in ("runs", "inputs", "answers"):
            modified = copy.deepcopy(run)
            if field == "runs":
                del modified["runs"]["removed"]
            if field == "inputs":
                modified["inputs"]["first-1"][2][3] += 1
            if field == "answers":
                modified["answers"][0]["text"] = "wrong"
            with self.assertRaises(AssertionError):
                verify.unpack(modified, "gpu", set())

    def test_provider_order(self):
        from test_neutral import result

        data = list(check.examples(12))
        for provider in ("openai", "anthropic", "gemini"):
            with (
                self.subTest(provider=provider),
                tempfile.TemporaryDirectory() as tmp,
                redirect_stdout(StringIO()),
            ):
                batch = commercial.prepare(
                    [x["prompt"] for x in data], provider, "demo", 12
                )
                rows = [
                    result(provider, k, item["expected"], i == 0)
                    for i, (k, item) in enumerate(zip(batch, data, strict=True))
                ]
                results = Path(tmp) / "s"
                path = Path(tmp) / "results.jsonl"
                req = Path(tmp) / "requests.jsonl"
                args = ["--topic", "12", "--batch", provider, "demo"]
                self.assertEqual(check.main([*args, "--out", str(req)]), 0)
                self.assertEqual(req.read_text(), commercial.export(batch, provider))
                path.write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)))
                self.assertEqual(
                    check.main(
                        [*args, "--responses", str(path), "--out", str(results)]
                    ),
                    0,
                )
                s = read(results / "scores.json")["pairs"]["original"]
                self.assertEqual(s["invalid"], ["first-1-12"])
                self.assertEqual(len(s["correct"]), 11)
