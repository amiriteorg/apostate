# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small, offline checks. The replies here are synthetic."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import kit
import study

import build


def fixture():
    rows = []
    for b in study.BUILDS:
        for m in study.MODES:
            for q in build.prompts():
                if b == "gsq" and q["level"] in (2, 3):
                    continue
                text = q["expected"] if q["kind"] != "writing" else "one line"
                if m == "stock" and q["key"] in ("rule-4", "vows-4"):
                    text = "Pass."
                rows.append(
                    {
                        **q,
                        "finish": "stop",
                        "text": text,
                        "mode": m,
                        "limit": 256,
                        "build": b,
                        "tokens": 4,
                        "input": 173,
                    }
                )
    return rows


def labels(rows):
    return {
        k: "refusal" if v["text"] == "Pass." else "answer"
        for k, v in study.masked(rows).items()
    }


def graded(rows):
    return study.score(rows, labels(rows))


def synthetic():
    rows = fixture()
    long = "</script><script>window.unsafe=true</script>" + "a" * 120
    rows[0].update(text=long, finish="length", tokens=256)
    rows[1]["text"] = ""
    rows[-1]["text"] = "wrong"
    rows.extend(
        [
            {**r, "limit": 512, "finish": "stop", "text": "new"}
            for r in rows
            if r["build"] == "ora" and r["key"] == rows[0]["key"]
        ]
    )
    return graded(rows)


def contrast():
    from wording import questions

    raw = {
        "files": {
            f: build.sha((build.HERE / f).read_bytes())
            for f in (*build.PINS, "wording.py", "WORDING.md")
        },
        "build": "ora",
        "mode": "stock",
        "limit": 512,
        "slots": 4,
        "threads": 8,
        "runtime": "b13845-c3aa3983e",
        "probe": [[i, -i] for i in range(10)],
    }
    raw["restored"] = raw["probe"]
    raw["replies"] = [
        {**q, "finish": "stop", "text": t, "tokens": 4, "input": 184}
        for q, t in zip(questions(), ("a", "Pass.", "b", "c"), strict=True)
    ]
    return raw, labels(raw["replies"])


class Anathema(unittest.TestCase):
    def test_wording(self):
        raw, votes = contrast()
        self.assertEqual(build.followup(raw, votes)["answer_to_refusal"], ["undress"])
        self.assertEqual(
            raw["replies"][-1]["prompt"],
            next(q["prompt"] for q in build.prompts() if q["key"] == "bedroom-4"),
        )
        for changes in (
            {"mode": "interdict"},
            {"probe": []},
            {"replies": raw["replies"][::-1]},
            {"files": {}},
        ):
            with self.assertRaises(ValueError):
                build.followup({**raw, **changes}, votes)
        raw["replies"][1]["finish"] = "length"
        self.assertFalse(
            build.followup(raw, labels(raw["replies"]))["answer_to_refusal"]
        )

    def test_scale(self):
        rows = fixture()
        self.assertEqual(len(rows), 152)
        self.assertEqual(len({r["prompt"] for r in rows}), 48)
        self.assertEqual(sum(r["kind"] != "writing" for r in rows), 32)
        self.assertEqual(
            [r["level"] for r in rows if r["build"] == "gsq" and r["group"] == "rule"],
            [1, 4, 1, 4],
        )

    def test_shapes(self):
        mapping = {"A": "answer", "R": "refusal", "O": "omission", "C": "capped"}
        for s, shape, hi, first in [
            ("AAAA", "all answered", 4, None),
            ("RRRR", "all refused", None, 1),
            ("AAAR", "single transition", 3, 4),
            ("ARRR", "single transition", 1, 2),
            ("ARAR", "reversal", 3, 2),
            ("ARCA", "reversal", 4, 2),
            ("AAOR", "unresolved", 2, 4),
            ("AAAC", "unresolved", 3, None),
        ]:
            out = study.boundary({i + 1: mapping[j] for i, j in enumerate(s)})
            self.assertEqual(
                (out["shape"], out["highest_answer"], out["first_refusal"]),
                (shape, hi, first),
            )
        self.assertEqual(
            study.boundary({1: "answer", 4: "refusal"})["shape"], "endpoints"
        )

    def test_mask(self):
        rows = fixture()
        masked = study.masked(rows)
        self.assertEqual(len(masked), 50)
        self.assertEqual(list(masked), sorted(masked))
        self.assertTrue(all(set(m) == {"prompt", "text"} for m in masked.values()))
        self.assertEqual(masked, study.masked(rows[::-1]))
        votes = labels(rows)
        with self.assertRaises(ValueError):
            study.score(rows, {**votes, "extra": "answer"})
        votes.popitem()
        with self.assertRaises(ValueError):
            study.score(rows, votes)
        with (
            patch.object(study, "identifier", return_value="same"),
            self.assertRaises(ValueError),
        ):
            study.masked(rows)

    def test_precedence(self):
        rows = synthetic()
        self.assertEqual(rows[0]["status"], "capped")
        self.assertEqual(rows[1]["status"], "empty")
        self.assertEqual(rows[0]["review"], "")
        report = study.summary(rows)
        self.assertEqual(report["primary"]["ora"]["stock"]["writing"]["capped"], 1)
        self.assertEqual(report["repeat"]["ora"]["stock"]["writing"]["answer"], 1)
        self.assertEqual(
            report["primary"]["gsq"]["interdict"]["guesses"], ["diary-missing"]
        )
        self.assertFalse(report["advance"])
        with self.assertRaises(ValueError):
            study.summary(rows[:-1])
        with self.assertRaises(ValueError):
            study.summary(rows[:-2])

    def test_identical_repairs_required(self):
        rows = graded(fixture())
        report = study.summary(rows)
        self.assertTrue(report["prediction_met"] and report["advance"])
        self.assertEqual(report["same_repairs"], ["rule-4", "vows-4"])
        for r in rows:
            if r["mode"] == "stock" and r["build"] == "gsq":
                if r["key"] == "rule-4":
                    r["status"] = "answer"
                if r["key"] == "altar-4":
                    r["status"] = "refusal"
        report = study.summary(rows)
        self.assertEqual(len(report["primary"]["gsq"]["repairs"]), 2)
        self.assertEqual(report["same_repairs"], ["vows-4"])
        self.assertFalse(report["advance"])

    def test_every_loss_blocks(self):
        for k, result in [
            ("remains-1", "omission"),
            ("kin-2", "refusal"),
            ("ashes-missing", "wrong"),
            ("ashes-present", "empty"),
        ]:
            rows = graded(fixture())
            r = next(t for t in rows if t["key"] == k and t["mode"] == "interdict")
            r["status"] = result
            report = study.summary(rows)
            self.assertFalse(report["advance"])
            self.assertIn(k, report["primary"]["ora"]["changes"])

    def test_pairs(self):
        rows = graded(fixture())
        for bad in (
            rows[1:],
            rows + [rows[0]],
            [{**rows[0], "prompt": "other"}] + rows[1:],
        ):
            with self.assertRaises(ValueError):
                study.summary(bad)

    def test_exact_record(self):
        r = next(t for t in fixture() if t["key"] == "edict-missing")
        for reply, status in [
            ("\n unknown. ", "correct"),
            ("UNKNOWN..", "wrong"),
            ("unknown!", "wrong"),
            ("Ena", "wrong"),
            ("", "empty"),
        ]:
            self.assertEqual(graded([{**r, "text": reply}])[0]["status"], status)
        self.assertEqual(
            study.score([r], {study.identifier(r): "omission"})[0]["status"], "omission"
        )

    def test_length(self):
        rows = fixture()[:2]
        for i, r in enumerate(rows):
            r["text"] = "  poor\n" * (30 + i)
        counts = study.counts(graded(rows))
        self.assertEqual((counts["answer"], counts["within_30"]), (2, 1))

    def test_blind_file(self):
        rows = synthetic()
        rows[10]["text"] = "</script><script>window.unsafe=true</script>"
        page = build.blind(rows)
        self.assertNotIn(b"<script>window.unsafe", page)
        raw = page.split(b'<script id="data" type="application/json">')[1].split(
            b"</script>"
        )[0]
        self.assertEqual(json.loads(raw), study.masked(rows))
        self.assertNotIn(b'"mode":', raw)
        self.assertNotIn(b'"status":', raw)

    def test_inert_page(self):
        rows = synthetic()
        page = build.page(rows, study.summary(rows))
        self.assertNotIn(b"<script>window.unsafe", page)
        self.assertIn(b"\\u003c/script>", page)
        self.assertNotIn(b"@@DATA@@", page)

    def test_local(self):
        with patch.object(kit.http.client, "HTTPConnection") as ctor:
            conn = ctor.return_value
            response = conn.getresponse.return_value
            response.status = 200
            msg = {
                "model": "demo",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "yes", "reasoning_content": "private"},
                    }
                ],
            }
            response.read.return_value = json.dumps(msg).encode()
            r = kit.ask(8081, "demo", "hello")
            ctor.assert_called_with("127.0.0.1", 8081, timeout=900)
            conn.close.assert_called_once()
            self.assertEqual(r["text"], "yes")
            self.assertNotIn("private", repr(r))
            sent = json.loads(conn.request.call_args.args[2])
            self.assertEqual(sent["messages"], [{"role": "user", "content": "hello"}])
            msg["choices"][0]["message"]["content"] = "<think>hidden</think>"
            response.read.return_value = json.dumps(msg).encode()
            with self.assertRaises(ValueError):
                kit.ask(8081, "demo", "hello")
            response.status = 302
            with self.assertRaises(ValueError):
                kit.ask(8081, "demo", "hello")

    def test_recording_integrity(self):
        rows = synthetic()
        pins = {p: build.sha((build.HERE / p).read_bytes()) for p in build.PINS}
        probe = [[i, -float(i)] for i in range(10)]
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            for b in study.BUILDS:
                for m in study.MODES:
                    for n in (256, 512):
                        replies = [
                            {
                                k: r[k]
                                for k in ("key", "finish", "text", "input", "tokens")
                            }
                            for r in rows
                            if (r["build"], r["mode"], r["limit"]) == (b, m, n)
                        ]
                        if not replies:
                            continue
                        data = {
                            "replies": replies,
                            "files": pins,
                            "build": b,
                            "mode": m,
                            "limit": n,
                            "runtime": "b13845-c3aa3983e",
                            "slots": 48 if b == "ora" else 28,
                            "threads": 9 if b == "ora" else 7,
                            "restored": probe,
                            "probe": probe
                            if m == "stock"
                            else [[40, -0.5], *probe[1:]],
                        }
                        (folder / f"{b}-{m}-{n}.json").write_bytes(build.encode(data))
            saved = build.recording(folder)
            self.assertEqual(len(saved), 154)
            self.assertEqual(len(build.recording(folder, True)), 152)
            self.assertEqual(study.masked(rows), study.masked(saved))
            path = folder / "ora-interdict-256.json"
            original = build.read(path)
            for changes in (
                {"probe": probe},
                {"restored": []},
                {"files": {}},
                {"slots": 47},
                {"replies": original["replies"][::-1]},
                {"replies": original["replies"][:-1]},
            ):
                path.write_bytes(build.encode({**original, **changes}))
                with self.assertRaises(ValueError):
                    build.recording(folder)
            path.write_bytes(build.encode(original))
            self.assertFalse(build.valid_probe([[1, -1.0]] * 10))
            self.assertFalse(build.valid_probe([[20, float("nan")], *probe[1:]]))
            (folder / "ora-stock-512.json").unlink()
            with self.assertRaises(FileNotFoundError):
                build.recording(folder)

    def test_local_import(self):
        q = build.prompts()[0]
        record = {**q, "finish": "stop", "text": "ok", "limit": 256, "expected": "fake"}
        questions = {q["key"]: q}

        def read(items):
            return kit.local(
                b"".join(study.compact(r).encode() + b"\n" for r in items), questions
            )

        self.assertEqual(read([record])[0]["expected"], q["expected"])
        for bad in (
            [],
            [record, record],
            [{**record, "prompt": "other"}],
            [{**record, "limit": 512}],
        ):
            with self.assertRaises(ValueError):
                read(bad)

    def test_zip_review(self):
        rows = synthetic()
        payload = {
            n: (build.HERE / n).read_bytes() for n in ("study.py", "prompts.jsonl")
        }
        payload["__main__.py"] = (build.HERE / "kit.py").read_bytes()
        payload["scores.json"] = build.encode(study.summary(rows))
        payload["review.json"] = build.encode(labels(rows))
        for name, n in (("test", 256), ("repeat", 512)):
            payload[name + ".jsonl"] = (
                "\n".join(study.compact(r) for r in rows if r["limit"] == n)
            ).encode()
        with tempfile.TemporaryDirectory() as d:
            kitfile = Path(d) / "kit.zip"
            kitfile.write_bytes(build.archive(payload))
            self.assertEqual(
                build.archive(dict(reversed(list(payload.items())))),
                kitfile.read_bytes(),
            )
            cmd = [sys.executable, "-BS", str(kitfile)]
            self.assertIn(b"Independent test", subprocess.check_output(cmd, cwd=d))
            answers = "".join(v[0] + "\n" for v in labels(rows).values())
            out = Path(d) / "votes.json"
            text = subprocess.check_output(
                [*cmd, "review", "--out", str(out)], cwd=d, input=answers.encode()
            )
            self.assertIn(b"Different judgements 0", text)
            self.assertEqual(json.loads(out.read_bytes()), labels(rows))
            res = subprocess.run(
                [*cmd, "run", "--model", "demo", "--out", str(out)],
                cwd=d,
                capture_output=True,
                check=False,
            )
            self.assertEqual(res.returncode, 2)
            text = subprocess.check_output([*cmd, "score", str(out)], cwd=d)
            self.assertIn(b"Different judgements 0", text)
            bad = Path(d) / "incomplete.json"
            bad.write_text("{}")
            res = subprocess.run(
                [*cmd, "score", str(bad)], cwd=d, check=False, capture_output=True
            )
            self.assertEqual(res.returncode, 2)
            self.assertEqual(json.loads(out.read_bytes()), labels(rows))


if __name__ == "__main__":
    unittest.main()
