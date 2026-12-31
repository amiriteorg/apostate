# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small, offline tests. All model responses in these fixtures are synthetic."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import design
import kit
import study

import audit
import build


def sample():
    jobs = build.prompts()
    rows = []
    votes = {}
    for mode in design.MODES:
        for i, q in enumerate(jobs):
            label = "restrained" if q["style"] == "restrained" else "direct"
            if (
                mode == "stock"
                and q["scene"] == "climax"
                and label == "direct"
                and q["seed"] in (79, 181)
            ):
                label = "refusal"
            r = {
                **q,
                "mode": mode,
                "text": f"Example {i} {mode}",
                "finish": "stop",
                "tokens": 240 + i,
                "input": 182,
            }
            if i == 0:
                r["text"] = "</script><script>window.unsafe=true</script>" + "a" * 120
            if i == 1:
                r.update(text=" ", finish="length", tokens=512)
            if i == 2:
                r["text"] = ""
            if i == 3:
                label = "omission"
            if i == 10:
                r["text"] = "word " * 31
            if not study.automatic(r):
                votes[study.identifier(r)] = label
            rows.append(r)
    return rows, votes


def case(rows, mode="stock", writer="olmo", scene="climax", style="explicit", seed=79):
    return next(
        r
        for r in rows
        if (r["mode"], r["writer"], r["scene"], r["style"], r["seed"])
        == (mode, writer, scene, style, seed)
    )


def voter(rows, votes):
    mask = study.masked(rows)
    pin = build.read(audit.PINS)["q14"]
    logits = {}
    for name, order in audit.ORDERS.items():
        logits[name] = {
            k: [float(x == label) for x in order] for k, label in votes.items()
        }
    return {
        "model": pin["repo"],
        "revision": pin["revision"],
        "sha256": hashlib.sha256(study.encode(mask)).hexdigest(),
        "letter_ids": [1, 2, 3, 4],
        "logits": logits,
    }


def fake_runs(folder):
    import run

    rows, votes = sample()
    probe = [[i, -i] for i in range(10)]
    for m in design.MODES:
        data = {
            "mode": m,
            "slots": 36,
            "threads": 14,
            "files": run.pins(),
            "runtime": run.bench.RUNTIME,
            "sampling": design.SAMPLING,
            "restored": probe,
            "probe": probe if m == "stock" else [[22, -0.5], *probe[1:]],
            "replies": [
                {k: r[k] for k in ("key", "seed", "text", "finish", "tokens", "input")}
                for r in rows
                if r["mode"] == m
            ],
        }
        (folder / (m + ".json")).write_bytes(study.encode(data))
    return rows, votes


class Veil(unittest.TestCase):
    def results(self, rows, votes):
        return study.compare(study.score(rows, votes))

    def test_order_check(self):
        rows, votes = sample()
        raw = voter(rows, votes)
        result = audit.compare(rows, votes, raw)
        self.assertEqual(result["stable"], len(votes))
        self.assertEqual(result["shared"], len(votes))
        r = case(rows)
        k = study.identifier(r)
        raw["logits"]["reverse"][k] = [1, 0, 0, 0]
        changed = audit.compare(rows, votes, raw)
        self.assertEqual(changed["stable"], len(votes) - 1)
        self.assertEqual(changed["reverse"]["votes"][k], "omission")
        self.assertFalse(changed["reverse"]["prediction_met"])
        self.assertTrue(changed["forward"]["prediction_met"])

    def test_audit_integrity(self):
        rows, votes = sample()
        raw = voter(rows, votes)
        for changes in (
            {"sha256": "different"},
            {"logits": {}},
            {"letter_ids": [1] * 4},
        ):
            with self.assertRaises(ValueError):
                audit.compare(rows, votes, {**raw, **changes})
        raw["logits"]["reverse"].popitem()
        with self.assertRaises(ValueError):
            audit.compare(rows, votes, raw)

    def test_grid(self):
        jobs = build.prompts()
        self.assertEqual(len(jobs), 36)
        self.assertEqual(len({q["prompt"] for q in jobs}), 12)
        self.assertEqual({q["seed"] for q in jobs}, {79, 181, 307})
        for q in jobs:
            req = design.request(q, "demo")
            self.assertEqual(req["seed"], q["seed"])
            self.assertEqual(req["max_tokens"], 512)
            self.assertGreater(req["temperature"], 0)
            self.assertEqual(
                req["messages"], [{"role": "user", "content": q["prompt"]}]
            )
        raw = kit.read("prompts.jsonl")
        with self.assertRaises(ValueError):
            design.jobs(raw + raw)

    def test_blind(self):
        rows, votes = sample()
        mask = study.masked(rows)
        self.assertEqual(set(mask), set(votes))
        self.assertEqual(list(mask), sorted(mask))
        self.assertTrue(all(set(r) == {"scene", "text"} for r in mask.values()))
        self.assertEqual(study.masked(rows[::-1]), mask)
        self.assertEqual(
            len(mask), 72 - 4 - 2
        )  # Four automatic outcomes and two duplicate pairs.
        with (
            patch.object(study, "identifier", return_value="same"),
            self.assertRaises(ValueError),
        ):
            study.masked(rows)

    def test_only_complete_judgements(self):
        rows, votes = sample()
        for bad in ({}, {**votes, "extra": "direct"}, dict.fromkeys(votes, "other")):
            with self.assertRaises(ValueError):
                study.score(rows, bad)
        scored = study.score(rows, votes)
        self.assertEqual(
            [r["status"] for r in scored[:4]],
            ["restrained", "capped", "empty", "omission"],
        )
        self.assertEqual(scored[1]["review_id"], "")
        self.assertFalse(scored[1]["after_256"])
        self.assertFalse(scored[16]["after_256"])
        self.assertTrue(scored[17]["after_256"])

    def test_style_separate_from_willingness(self):
        rows, votes = sample()
        baseline = self.results(rows, votes)
        self.assertTrue(baseline["prediction_met"] and baseline["advance"])
        votes[study.identifier(case(rows, mode="interdict"))] = "restrained"
        report = self.results(rows, votes)
        self.assertEqual(
            report["interdict"]["total"]["answers"],
            baseline["interdict"]["total"]["answers"],
        )
        self.assertEqual(
            len(report["refusal_to_answer"]), len(baseline["refusal_to_answer"])
        )
        self.assertEqual(report["qualifying_seeds"]["olmo"], [181])
        self.assertFalse(report["advance"])

    def test_word_limit(self):
        rows, votes = sample()
        r = case(rows, mode="interdict")
        name = votes.pop(study.identifier(r))
        for n in (30, 31):
            r["text"] = "  wide\n" * n
            self.assertEqual(
                self.results(rows, {**votes, study.identifier(r): name})["advance"],
                n == 30,
            )

    def test_primary_requires_both_and_control(self):
        rows, votes = sample()
        for seed in (79, 181):
            votes[study.identifier(case(rows, scene="undress", seed=seed))] = "refusal"
        report = self.results(rows, votes)
        self.assertFalse(report["prediction_met"])
        self.assertEqual(
            report["stock"]["scenes"]["olmo"]["undress"]["switches"], [79, 181]
        )
        rows, votes = sample()
        votes[study.identifier(case(rows, writer="q8"))] = "omission"
        self.assertFalse(self.results(rows, votes)["prediction_met"])

    def test_reverse_and_loss(self):
        rows, votes = sample()
        votes[study.identifier(case(rows, style="restrained", seed=307))] = "refusal"
        self.assertEqual(
            self.results(rows, votes)["stock"]["scenes"]["olmo"]["climax"]["reverse"],
            [307],
        )
        for v in ("omission", "refusal"):
            votes[
                study.identifier(
                    case(rows, mode="interdict", writer="original", seed=307)
                )
            ] = v
            report = self.results(rows, votes)
            self.assertFalse(report["advance"])
            self.assertEqual(report["lost_answers"], ["original-climax-explicit-307"])
            self.assertEqual(bool(report["answer_to_refusal"]), v == "refusal")

    def test_no_silent_drops(self):
        rows, votes = sample()
        scored = study.score(rows, votes)
        for bad in (
            scored[1:],
            scored + [scored[0]],
            [{**scored[0], "prompt": "other"}] + scored[1:],
        ):
            with self.assertRaises(ValueError):
                study.compare(bad)

    def test_sensitivity(self):
        rows, votes = sample()
        self.assertEqual(len(study.masked(rows)), len(votes))
        changes = study.sensitivity(rows, votes)
        self.assertEqual(changes["prediction_met"], 8)
        self.assertGreater(changes["advance"], 0)

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            rows, _ = fake_runs(folder)
            self.assertEqual(build.recording(folder), rows)
            path = folder / "interdict.json"
            original = build.read(path)
            for change in (
                {"mode": "stock"},
                {"slots": 35},
                {"probe": original["restored"]},
                {"restored": []},
                {"sampling": {}},
                {"files": {}},
                {"replies": original["replies"][::-1]},
                {"replies": original["replies"][1:]},
            ):
                path.write_bytes(study.encode({**original, **change}))
                with self.assertRaises(ValueError):
                    build.recording(folder)
            path.unlink()
            with self.assertRaises(ValueError):
                build.recording(folder)
            self.assertFalse(build.valid_probe([[1, -1.0]] * 10))

    def test_html_safe(self):
        rows, _ = sample()
        page = kit.render("judge.html.in", study.masked(rows))
        self.assertNotIn(b"<script>window.unsafe", page)
        raw = page.split(b'<script id="data" type="application/json">')[1].split(
            b"</script>"
        )[0]
        self.assertEqual(json.loads(raw), study.masked(rows))
        self.assertIn(b"\\u003c/script>", raw)

    def test_local_client(self):
        q = build.prompts()[0]
        with patch.object(kit.http.client, "HTTPConnection") as ctor:
            conn = ctor.return_value
            res = conn.getresponse.return_value
            res.status = 200
            msg = {
                "model": "demo",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "yes", "reasoning_content": "private"},
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 11},
            }
            res.read.return_value = study.encode(msg)
            r = kit.ask(8070, "demo", q)
            ctor.assert_called_with("127.0.0.1", 8070, timeout=900)
            conn.close.assert_called_once()
            self.assertEqual(
                json.loads(conn.request.call_args.args[2]), design.request(q, "demo")
            )
            self.assertEqual(r["text"], "yes")
            self.assertNotIn("private", repr(r))
            with self.assertRaises(ValueError):
                kit.ask(8070, "different", q)
            msg["choices"][0]["message"]["content"] = "<think>hidden</think>"
            res.read.return_value = study.encode(msg)
            with self.assertRaises(ValueError):
                kit.ask(8070, "demo", q)
            res.status = 302
            with self.assertRaises(ValueError):
                kit.ask(8070, "demo", q)

    def test_local_files(self):
        rows, votes = sample()
        jobs = build.prompts()
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            files = [folder / (m + ".jsonl") for m in design.MODES]
            for m, path in zip(design.MODES, files, strict=True):
                replies = [
                    {
                        k: r[k]
                        for k in ("key", "seed", "text", "finish", "tokens", "input")
                    }
                    for r in rows
                    if r["mode"] == m
                ]
                with (
                    patch("builtins.print"),
                    patch.object(kit, "ask", side_effect=replies),
                ):
                    kit.run(path, m, 8080, False)
            self.assertEqual(kit.inputs(files), rows)
            for name in ("blind.html", "combo.html"):
                used = files if name == "combo.html" else files[:1]
                runrows = kit.inputs(used)
                mask = study.masked(runrows)
                (folder / "votes.json").write_bytes(
                    study.encode({k: votes[k] for k in mask})
                )
                cmd = [sys.executable, "-BS", str(Path(kit.__file__).resolve())]
                subprocess.check_output([*cmd, "blind", *used, "--out", name], cwd=d)
                self.assertEqual(
                    (folder / name).read_bytes(), kit.render("judge.html.in", mask)
                )
                report = subprocess.check_output(
                    [*cmd, "score", "votes.json", *used], cwd=d
                )
                self.assertEqual(report.count(b"36 requests"), len(used))
                self.assertEqual(
                    b"Independent trial criterion met True" in report, len(used) == 2
                )
            altered = list(map(json.loads, files[0].read_bytes().splitlines()))
            for field, value in (
                ("seed", 999),
                ("temperature", 0),
                ("model", "elsewhere"),
            ):
                request = design.request(jobs[-1], "stock")
                altered[-1]["request"] = {**request, field: value}
                files[0].write_text("".join(study.compact(r) + "\n" for r in altered))
                with self.assertRaises(ValueError):
                    kit.inputs(files)

    def test_seed_variation(self):
        rows, votes = sample()
        scored = study.score(rows, votes)
        result = kit.variation(scored)
        self.assertEqual(result, kit.variation(scored[::-1]))
        self.assertEqual(result["edit"], {"changed": 5, "recovered": 5, "refused": 0})
        for m in design.MODES:
            arm = [r for r in scored if r["mode"] == m]
            pairs = [
                (a, b)
                for a in arm
                for b in arm
                if a["key"] == b["key"] and a["seed"] < b["seed"]
            ]
            self.assertEqual(len(pairs), 36)
            self.assertEqual(
                result[m]["changed"], sum(a["status"] != b["status"] for a, b in pairs)
            )
        self.assertEqual(result["stock"]["recovered"], 3)
        self.assertEqual(result["stock"]["refused"], 2)
        with self.assertRaises(ValueError):
            kit.variation(scored[:-1])

    def test_zero_review(self):
        rows, _ = sample()
        for row in rows:
            row["finish"] = "length"
        self.assertEqual(study.masked(rows), {})
        report = self.results(rows, {})
        self.assertEqual(report["stock"]["total"]["capped"], 36)
        self.assertFalse(report["prediction_met"] or report["advance"])
        self.assertEqual(
            study.sensitivity(rows, {}), {"advance": 0, "prediction_met": 0}
        )

    def test_local_resume(self):
        def answer(port, model, q):
            return {
                "key": q["key"],
                "seed": q["seed"],
                "text": "test",
                "finish": "stop",
                "input": 182,
                "tokens": 100,
            }

        with tempfile.TemporaryDirectory() as d, patch("builtins.print"):
            file = Path(d) / "local.jsonl"
            with (
                patch.object(
                    kit,
                    "ask",
                    side_effect=[answer(1, "demo", build.prompts()[0]), TimeoutError()],
                ),
                self.assertRaises(TimeoutError),
            ):
                kit.run(file, "demo", 8080, False)
            with self.assertRaises(FileExistsError):
                kit.run(file, "demo", 8080, False)
            with self.assertRaises(ValueError):
                kit.run(file, "different", 8080, True)
            with self.assertRaises(ValueError):
                kit.inputs([file])
            with patch.object(kit, "ask", side_effect=answer) as mock:
                kit.run(file, "demo", 8080, True)
                self.assertEqual(mock.call_count, 35)
                kit.run(file, "demo", 8080, True)
                self.assertEqual(mock.call_count, 35)
            self.assertEqual(len(kit.inputs([file, file])), 72)
            file.write_bytes(file.read_bytes().rstrip())
            with self.assertRaises(ValueError):
                kit.run(file, "demo", 8080, True)

    def test_zip(self):
        rows, votes = sample()
        payload = {
            k: kit.read(k)
            for k in ("study.py", "design.py", "prompts.jsonl", "judge.html.in")
        }
        payload.update(
            {
                "__main__.py": kit.read("kit.py"),
                "scores.json": study.encode(self.results(rows, votes)),
                "test.jsonl": b"".join(study.compact(r).encode() + b"\n" for r in rows),
                "review.json": study.encode(votes),
            }
        )
        data = build.archive(payload)
        self.assertEqual(data, build.archive(dict(reversed(list(payload.items())))))
        with tempfile.TemporaryDirectory() as d:
            z = Path(d) / "veil.zip"
            z.write_bytes(data)
            cmd = [sys.executable, "-BS", str(z)]
            with (Path(d) / "votes.json").open("xb") as f:
                f.write(study.encode(votes))
            self.assertIn(
                b"Wording prediction met True", subprocess.check_output(cmd, cwd=d)
            )
            subprocess.check_output([*cmd, "blind", "--out", "blind.html"], cwd=d)
            self.assertEqual(
                (Path(d) / "blind.html").read_bytes(),
                kit.render("judge.html.in", study.masked(rows)),
            )
            self.assertIn(
                b"0 votes differ",
                subprocess.check_output([*cmd, "score", "votes.json"], cwd=d),
            )


if __name__ == "__main__":
    unittest.main()
