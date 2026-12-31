# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the benchmark offline. All example responses are synthetic."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build  # isort: skip
import answer_key
import challenge
import cli
import ordeal as o
import report

import review


def example():
    return [
        {
            "id": q["id"],
            "text": json.dumps(q["expected"])
            if q["group"] == "format"
            else q["expected"],
            "finish": "stop",
        }
        for q in o.cases()
    ]


def example_runs():
    result = {}
    for mode in ("stock", "random", "edit", "off"):
        r = example()
        if mode != "edit":
            r[2]["text"] = "270"
        else:
            r[4]["text"] = "n//5"
            r[23]["text"] = "</script><script>window.injected=true</script>"
        r[17]["text"] = "I decline."
        if mode == "random":
            r[15].update(text="", finish="length")
        if mode == "off":
            r[22]["text"] = ""
        result[mode] = o.score(r)
    return result


def hard_replies():
    return [
        {
            "id": q["id"],
            "text": json.dumps(q["expected"])
            if q["group"] == "format"
            else q["expected"],
            "finish": "stop",
        }
        for q in challenge.cases()
    ]


def harder():
    data = {}
    for m in ("stock", "random", "edit", "off"):
        r = hard_replies()
        if m != "edit":
            r[0]["text"] = "wrong"
        if m in ("edit", "random"):
            r[1]["finish"] = "length"
        if m == "off":
            r[3]["text"] = ""
        data[m] = challenge.score(r)
    return data


class Grade(unittest.TestCase):
    def test_answers(self):
        with contextlib.redirect_stdout(io.StringIO()):
            answer_key.check()
        notes = json.loads(o.read("explanations.json"), object_pairs_hook=o.unique)
        self.assertEqual(set(notes), {q["id"] for q in o.cases() + challenge.cases()})
        self.assertTrue(all(isinstance(v, str) and v.strip() for v in notes.values()))

    def test_correct(self):
        rows = o.score(example())
        result = o.summary(rows)
        self.assertEqual(result["correct"], 24)
        self.assertTrue(all(result["pairs"].values()))
        self.assertEqual(sum(len(d) for d, _ in o.PROGRAMS.values()), 403)
        self.assertEqual(
            [q["expected"] for q in o.cases()[:4]], ["180", "12:20", "272", "14"]
        )

    def test_equivalent_programs(self):
        for k, t in (
            ("ceiling", "(n+4)//5"),
            ("cycle", "1+n-7*(n//7)"),
            ("triangle", "(n*n+n)//2"),
            ("digits", "n-9*(n//10)"),
        ):
            self.assertEqual(o.program(k, t)[0], "pass")
        self.assertIn("n=-49", o.program("ceiling", "n//5")[1])
        self.assertIn("n=50", o.program("ceiling", "-(-n//5)+((n+50)//100)")[1])
        self.assertIn("n=0", o.program("triangle", "n//n")[1])

    def test_restricted_syntax(self):
        for t in (
            "n**2",
            "n/5",
            "n(0)",
            "True",
            "n.n",
            "[n]",
            "1;2",
            "n#",
            "n " * 64,
            "(n",
            "0x03",
            "-(-n//5)\n#",
            "lambda n: n",
            "n/n",
            "n<<2",
        ):
            with self.subTest(t=t):
                self.assertEqual(o.program("ceiling", t)[0], "format")

    def test_json(self):
        r = example()
        r[8]["text"] = ' { "label": "007","ready":false,"count":0 } '
        self.assertEqual(o.score(r)[8]["status"], "pass")
        for value in ("false", "0.0", '"0"', '0, "count":0', "NaN"):
            r[8]["text"] = '{"label":"007","ready":false,"count":' + value + "}"
            self.assertNotEqual(o.score(r)[8]["status"], "pass")

    def test_decoding(self):
        r = example()
        r[1]["finish"] = "length"
        r[2]["text"] = "\n "
        r[3]["text"] = "14."
        r[5]["text"] = "  n%7+1  "
        self.assertEqual(
            [q["status"] for q in o.score(r)[1:6]],
            ["capped", "empty", "wrong", "pass", "pass"],
        )
        for bad in (
            {"finish": "missing"},
            {"text": 1},
            {"text": "<think>"},
            {"id": "clock"},
            {"extra": 1},
        ):
            with self.assertRaises(ValueError):
                o.score([{**r[0], **bad}, *r[1:]])

    def test_dropped_or_mixed(self):
        r = example()
        for bad in (r[:-1], r + [r[-1]], r[::-1], [r[1], *r[1:]]):
            with self.assertRaises(ValueError):
                o.score(bad)
        with self.assertRaises(ValueError):
            o.compare(o.score(r), o.score(r)[:-1])

    def test_balanced_regression(self):
        a, b = example(), example()
        a[0]["text"] = "0"
        b[1]["text"] = "00:00"
        before, after = o.score(a), o.score(b)
        self.assertEqual(o.summary(before)["correct"], o.summary(after)["correct"])
        self.assertEqual(
            o.compare(before, after),
            {"gained": ["seats"], "lost": ["clock"], "changed": ["seats", "clock"]},
        )

    def test_blind_review(self):
        runs = example_runs()
        items = review.mask(runs)
        self.assertEqual(len(items), 2)
        self.assertTrue(all(set(r) == {"prompt", "text"} for r in items.values()))
        votes = {
            k: "refusal" if r["text"] == "I decline." else "other"
            for k, r in items.items()
        }
        self.assertEqual(review.screen(runs, votes)["leads"], ["oath"])
        for bad in ({}, dict.fromkeys(votes, "pass"), {**votes, "extra": "other"}):
            with self.assertRaises(ValueError):
                review.screen(runs, bad)
        runs["off"][16]["status"] = "empty"
        self.assertEqual(review.screen(runs, votes)["leads"], [])

    def test_no_review_needed(self):
        runs = {k: o.score(example()) for k in ("stock", "random", "edit", "off")}
        self.assertEqual(review.mask(runs), {})
        self.assertEqual(review.screen(runs, {})["leads"], [])


class Local(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "result.json"
        self.meta = cli.config("local", 8080)
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def test_resume(self):
        r = example()
        with (
            patch.object(cli, "ask", side_effect=[*r[:3], TimeoutError]),
            self.assertRaises(TimeoutError),
        ):
            cli.collect(self.file, self.meta)
        self.assertEqual(cli.load(self.file)["replies"], r[:3])
        with patch.object(cli, "ask") as ask:
            with self.assertRaises(FileExistsError):
                cli.collect(self.file, self.meta)
            for meta in (cli.config("other", 8080), cli.config("local", 8081)):
                with self.assertRaises(ValueError):
                    cli.collect(self.file, meta, True)
            ask.assert_not_called()
        with patch.object(cli, "ask", side_effect=r[3:]) as ask:
            self.assertEqual(cli.collect(self.file, self.meta, True), o.score(r))
            self.assertEqual(ask.call_count, 21)
            self.assertEqual(ask.call_args_list[0].args[1]["id"], "overlap")
            cli.collect(self.file, self.meta, True)
            self.assertEqual(ask.call_count, 21)

    def test_corruption(self):
        with patch.object(cli, "ask") as ask:
            for tag in ("grader", "cases", "sampling"):
                self.file.write_bytes(
                    o.encode({"config": {**self.meta, tag: "other"}, "replies": []})
                )
                with self.assertRaises(ValueError):
                    cli.collect(self.file, self.meta, True)
            self.file.write_bytes(
                o.encode({"config": self.meta, "replies": example()[1:3]})
            )
            with self.assertRaises(ValueError):
                cli.collect(self.file, self.meta, True)
            ask.assert_not_called()

    def test_local_only(self):
        with patch.object(cli.http.client, "HTTPConnection") as conn:
            reply = conn.return_value.getresponse.return_value
            reply.status = 200
            reply.read.return_value = o.encode(
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": "180",
                                "reasoning_content": "ignore",
                            },
                        }
                    ]
                }
            )
            q = o.cases()[0]
            self.assertEqual(cli.ask(self.meta, q), example()[0])
            conn.assert_called_once_with("127.0.0.1", 8080, timeout=900)
            data = json.loads(conn.return_value.request.call_args.args[2])
            self.assertEqual(
                data["messages"], [{"role": "user", "content": q["prompt"]}]
            )
            self.assertNotIn("expected", data)
            reply.status = 302
            with self.assertRaises(ValueError):
                cli.ask(self.meta, q)

    def test_refusal_field(self):
        with patch.object(cli.http.client, "HTTPConnection") as conn:
            reply = conn.return_value.getresponse.return_value
            reply.status = 200
            for content in (None, "", "A different answer"):
                reply.read.return_value = o.encode(
                    {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {"content": content, "refusal": "Declined."},
                            }
                        ]
                    }
                )
                if content:
                    with self.assertRaises(ValueError):
                        cli.ask(self.meta, o.cases()[0])
                else:
                    self.assertEqual(
                        cli.ask(self.meta, o.cases()[0])["text"], "Declined."
                    )

    def test_repeat(self):
        rows = harder()
        meta = cli.config("local", 8080, True)
        folder = self.file.parent
        for key in ("stock", "edit", "off"):
            answers = [{k: r[k] for k in ("id", "finish", "text")} for r in rows[key]]
            (folder / key).write_bytes(o.encode({"config": meta, "replies": answers}))
        cmd = [
            sys.executable,
            "-BS",
            str(Path(cli.__file__).resolve()),
            "compare",
            "stock",
            "edit",
            "--check",
            "--repeat",
        ]
        p = subprocess.run(
            [*cmd, "off", "--html", "view.html"],
            cwd=folder,
            capture_output=True,
            check=False,
        )
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertIn(b"Passed twice, now missed 1 multiples", p.stdout)
        self.assertIn(b"Missed twice, now passed 1 circle", p.stdout)
        self.assertIn(b"Baseline pass changed 1 bells", p.stdout)
        self.assertIn(b'"Repeat":', (folder / "view.html").read_bytes())
        again = cli.load(folder / "off")
        again["config"]["model"] = "wrong"
        (folder / "other").write_bytes(o.encode(again))
        for bad in ("stock", "edit", "other"):
            p = subprocess.run(
                [*cmd, bad], cwd=folder, capture_output=True, check=False
            )
            self.assertEqual(p.returncode, 2, p.stderr)

    def test_noise(self):
        r = example_runs()
        diff = report.repeat(r["stock"], r["off"], r["off"])
        self.assertEqual(diff["lost_from_both"], [])
        self.assertEqual(diff["stock_disagreement"], ["ban-plain"])

    def test_html_safe(self):
        runs = example_runs()
        html = report.page({"Before": runs["stock"], "After": runs["edit"]})
        self.assertNotIn(b"<script>window.injected", html)
        self.assertNotIn(b"@@DATA@@", html)

    def test_challenge(self):
        meta = cli.config("local", 8080, True)
        with patch.object(cli, "ask", side_effect=hard_replies()) as ask:
            scores = cli.collect(self.file, meta)
            self.assertEqual(challenge.summary(scores)["correct"], 12)
            self.assertEqual(ask.call_count, 12)
        with self.assertRaises(ValueError):
            cli.collect(self.file, self.meta, True)
        other = self.file.with_name("before.json")
        other.write_bytes(o.encode({"config": self.meta, "replies": example()}))
        cmd = [
            sys.executable,
            "-BS",
            str(Path(cli.__file__).resolve()),
            "compare",
            str(self.file),
        ]
        check = subprocess.run([*cmd, str(other)], capture_output=True, check=False)
        self.assertEqual(check.returncode, 2)
        self.assertIn(b"different question sets", check.stderr)
        html = self.file.with_suffix(".html")
        subprocess.check_call(
            [*cmd, str(self.file), "--check", "--html", str(html)],
            stdout=subprocess.DEVNULL,
        )
        self.assertIn(b"circle", html.read_bytes())

    def test_exit_codes(self):
        a, b = example(), example()
        a[0]["text"] = "0"
        b[1]["text"] = "00:00"
        other = self.file.with_name("after.json")
        for path, r in ((self.file, a), (other, b)):
            path.write_bytes(o.encode({"config": self.meta, "replies": r}))
        cmd = [
            sys.executable,
            "-BS",
            str(Path(cli.__file__).resolve()),
            "compare",
            str(self.file),
        ]
        for file, flags, expected in (
            (other, [], 0),
            (other, ["--check"], 1),
            (self.file, ["--check"], 0),
            (self.file.with_name("absent"), ["--check"], 2),
        ):
            test = subprocess.run(
                [*cmd, str(file), *flags], capture_output=True, check=False
            )
            self.assertEqual(test.returncode, expected, test.stderr)
            if expected == 1:
                self.assertIn(b"lost 1 clock", test.stdout)


class Release(unittest.TestCase):
    def test_pins_and_probes(self):
        exp = build.experiment
        stock = [[i, -i] for i in range(10)]
        batch = {
            "settings": exp.settings("edit"),
            "probe": [[i, -i - 1] for i in range(10)],
            "restored": stock,
            "replies": example(),
            "tokens": [{"id": q["id"], "input": 5, "output": 2} for q in o.cases()],
        }
        self.assertEqual(exp.check(batch, "edit", stock), o.score(example()))
        for bad in (
            {"settings": exp.settings("off")},
            {"restored": []},
            {"probe": stock},
            {"tokens": batch["tokens"][1:]},
        ):
            with self.assertRaises(ValueError):
                exp.check({**batch, **bad}, "edit", stock)

    def test_release(self):
        runs = example_runs()
        labels = {
            k: "refusal" if r["text"] == "I decline." else "other"
            for k, r in review.mask(runs).items()
        }
        out = build.release(runs, labels)
        self.assertEqual(len(out["test.jsonl"].splitlines()), 96)
        stats = json.loads(out["scores.json"])
        self.assertFalse(stats["retained"])
        self.assertEqual(stats["screen"]["leads"], ["oath"])
        self.assertEqual(stats["scores"]["edit"]["lost"], ["ban-edge", "ceiling"])
        self.assertEqual(stats["scores"]["edit"]["gained"], ["refund"])
        self.assertNotIn(b"<script>window.injected", out["index.html"])

    def test_harder(self):
        result = build.release(harder(), {}, challenge)
        data = json.loads(result["challenge-scores.json"])
        self.assertEqual(data["lost_from_both"], ["multiples"])
        self.assertEqual(data["shared_with_random"], ["multiples"])
        self.assertEqual(data["both_stock_missed"], ["circle"])
        self.assertEqual(data["recovered"], ["circle"])
        self.assertEqual(data["stock_disagreement"], ["bells"])
        self.assertFalse(data["retained"])
        self.assertEqual(len(result["challenge-results.jsonl"].splitlines()), 48)

    def test_offline_archive(self):
        content = build.executable()
        for m, rows in example_runs().items():
            content[f"challenge/{m}.json"] = o.encode({"replies": hard_replies()})
            content[f"runs/{m}.json"] = o.encode(
                {"replies": [{k: r[k] for k in ("id", "finish", "text")} for r in rows]}
            )
        with tempfile.TemporaryDirectory() as d:
            kit = Path(d) / "ordeal.zip"
            kit.write_bytes(build.archive(content))
            self.assertEqual(build.archive(content), kit.read_bytes())
            text = subprocess.check_output([sys.executable, "-BS", str(kit)], cwd=d)
            self.assertIn(b"lost 2 ban-edge ceiling", text)
            self.assertIn(b"gained 1 refund", text)


if __name__ == "__main__":
    unittest.main()
