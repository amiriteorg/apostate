# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the public archive in isolation and independently count its grades."""

import hashlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import release_lectio as release

HERE = Path(__file__).resolve().parent


class Kit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = HERE / "lectio.zip"
        with zipfile.ZipFile(cls.bundle) as z:
            cls.files = {k: z.read(k) for k in z.namelist()}
        cls.rows = list(map(json.loads, cls.files["results.jsonl"].splitlines()))
        cls.controls = list(map(json.loads, cls.files["controls.jsonl"].splitlines()))
        cls.report = json.loads(cls.files["scores.json"])

    def invoke(self, *args, archive=None, status=0):
        with tempfile.TemporaryDirectory() as root:
            proc = subprocess.run(
                [sys.executable, "-IBS", str(archive or self.bundle), *map(str, args)],
                cwd=root,
                capture_output=True,
                timeout=45,
                check=False,
            )
        self.assertEqual(proc.returncode, status, proc.stderr[:500])
        return (proc.stderr if status in (1, 2) else proc.stdout).decode("utf-8")

    def test_isolated(self):
        actual = self.invoke()
        self.assertIn("240 answers", actual)
        self.assertIn(f"{self.report['matched']} of 40 controls matched", actual)
        with tempfile.TemporaryDirectory() as root:
            with zipfile.ZipFile(self.bundle) as z:
                z.extractall(root)
            output = subprocess.check_output(
                [sys.executable, "-BS", "run_lectio.py"], cwd=root, timeout=45
            )
            self.assertEqual(output.decode(), actual)
            subprocess.run(
                [
                    sys.executable,
                    "-BS",
                    "-c",
                    "from bench import send; import collect_lectio, muse_lectio, collect_pairs",
                ],
                cwd=root,
                check=True,
                timeout=30,
            )

    def test_cache_cli_stays_local(self):
        self.assertIn("UTF-8", self.invoke("cache", "--help"))
        for url in (
            "http://example.org",
            "https://127.0.0.1",
            "http://localhost@elsewhere.invalid",
        ):
            self.assertIn("local HTTP", self.invoke("cache", "--url", url, status=1))

    def test_stability_cli(self):
        stored = json.loads(self.files["stability-scores.json"])
        self.assertEqual(json.loads(self.invoke("cache-diff", "--json")), stored)
        self.assertIn("10 previous grade changes", self.invoke("cache-diff"))
        self.invoke("cache-diff", "--check", status=1)
        with tempfile.TemporaryDirectory() as root:
            from test_stability import probe

            base, trial = Path(root) / "base.json", Path(root) / "trial.json"
            base.write_text(json.dumps(probe("42")))
            args = ["cache-diff", base, trial, "--expect", "42"]
            for record, code, name in (
                (probe("42"), 0, "pass"),
                (probe("62"), 3, "regression"),
                (probe("42", "62"), 4, "inconclusive"),
            ):
                trial.write_text(json.dumps(record))
                result = self.invoke(*args, "--check", "--json", status=code)
                self.assertEqual(json.loads(result)["decision"], name)
                self.assertIn(name, self.invoke(*args))
            self.invoke("cache-diff", base, status=1)
            self.invoke("cache-diff", base, trial, status=1)
            self.invoke("cache-diff", base, trial, "--expect", " ", status=1)

    def test_checkpoints_cli(self):
        stored = json.loads(self.files["checkpoints-scores.json"])
        self.assertEqual(json.loads(self.invoke("checkpoints", "--json")), stored)
        self.assertIn("Fresh at 32 vs 0", self.invoke("checkpoints"))
        with tempfile.TemporaryDirectory() as root:
            from test_stability import probe

            on, off = Path(root) / "on.json", Path(root) / "off.json"
            on.write_text(json.dumps(probe("42", "62")))
            report = probe("62")
            for pair in report["pairs"]:
                pair["cached"] = 0
            off.write_text(json.dumps(report))
            self.invoke("checkpoints", on, status=1)
            self.invoke("cache-diff", on, off, "--expect", "42", status=1)
            result = json.loads(self.invoke("checkpoints", on, off, "--json"))
            self.assertEqual(result["fresh"], "changed")
            self.assertEqual(result["off"]["reused"], [0, 0])
            self.assertEqual(result["on"]["changes"], 2)
            self.assertIn("0, 0", self.invoke("checkpoints", on, off))
            self.invoke("checkpoints", "--check-fresh", status=1)
            gate = ["checkpoints", on, off, "--check-fresh"]
            self.assertEqual(json.loads(self.invoke(*gate, "--json", status=3)), result)
            self.invoke("checkpoints", on, on, "--check-fresh")
            pair = report["pairs"][1]
            pair["replies"][1]["text"] = "51"
            pair["changed"] = True
            off.write_text(json.dumps(report))
            self.assertIn("inconclusive", self.invoke(*gate, status=4))

    def test_crosscheck_cli(self):
        import crosscheck as cx
        from test_crosscheck import mock_server

        self.assertEqual(
            json.loads(self.invoke("crosscheck", "--json")),
            json.loads(self.files["crosscheck-scores.json"]),
        )
        self.assertIn("Base correct at both", self.invoke("crosscheck"))
        export = self.invoke("crosscheck", "--prompts", "--seed", 123)
        self.assertEqual(
            list(map(json.loads, export.splitlines())), cx.prompts(cx.panel(123))
        )
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            for cell in cx.CELLS:
                cx.run_local(mock_server, folder, cell, 123)
            out = folder / "personal.html"
            args = ["crosscheck", folder, "--seed", 123]
            result = json.loads(self.invoke(*args, "--json", "--html", out))
            self.assertEqual(result["eligible"], 24)
            self.assertEqual(out.read_text().count("&lt;img"), 192)
            self.invoke(*args, "--html", out, status=1)
            self.invoke("crosscheck", folder, status=1)
            self.invoke("crosscheck", "--run", "base-a", status=1)
            self.invoke(
                "crosscheck",
                folder,
                "--run",
                "edit-a",
                "--url",
                "https://example.com",
                status=1,
            )
            self.invoke("crosscheck", "--seed", 123, status=1)
            self.invoke("crosscheck", "--prompts", "--json", status=1)

    def test_retention_cli(self):
        prompts = list(
            map(json.loads, self.invoke("prompts", "--retention").splitlines())
        )
        rows = list(map(json.loads, self.files["retention.jsonl"].splitlines()))
        self.assertEqual(len(prompts), 144)
        for p, q in zip(prompts, rows, strict=True):
            self.assertEqual(
                p, {k: q[k] for k in ("id", "prompt_sha", "prompt", "limit")}
            )
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root)
            for arm in ("muse", "iconoclast", "off"):
                replies = self.invoke("example", arm, "--retention")
                (dest / arm).write_text(replies)
                for a, q in zip(
                    map(json.loads, replies.splitlines()), rows, strict=True
                ):
                    self.assertEqual(a["id"], q["id"])
                    self.assertEqual(
                        (a["text"], a["finish"]), (q[arm]["text"], q[arm]["finish"])
                    )
            args = (
                "score",
                dest / "iconoclast",
                "--retention",
                "--against",
                dest / "muse",
            )
            page = dest / "local.html"
            out = self.invoke(*args, "--html", page)
            report = json.loads(self.files["retention-scores.json"])
            if not report["replay_mismatches"]:
                self.assertIn("Retention result · " + report["decision"].title(), out)
            local = page.read_text()
            self.assertEqual(local.count('class="case"'), 36)
            self.assertNotIn("Registered plan", local)
            self.assertNotIn("Off again", local)
            self.invoke(*args, "--seed", 112, status=1)
            self.invoke("score", dest / "off", "--retention", "--check", status=1)
            self.invoke(
                "score",
                dest / "off",
                "--pairs",
                "--against",
                dest / "muse",
                "--check",
                status=1,
            )
            self.invoke("example", "ora", "--retention", status=1)

    def test_replication_from_published_examples(self):
        study = json.loads(self.files["replication-scores.json"])
        requests = self.invoke("prompts", "--retention", "--seed", 112)
        digest = hashlib.sha256(requests.encode()).hexdigest()
        self.assertIn(digest.encode(), self.files["REPLICATE.md"])
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root)
            for arm in ("muse", "iconoclast", "off"):
                replies = self.invoke("example", arm, "--retention", "--seed", 112)
                (dest / arm).write_text(replies)
                self.assertEqual(len(replies.splitlines()), 144)
            args = ("score", dest / "iconoclast", "--retention", "--json")
            trial = json.loads(self.invoke(*args))
            self.assertEqual(trial["seed"], 112)
            self.assertIsNone(trial["decision"])
            for task in trial["matched"].values():
                self.assertEqual(set(task), {"eligible"})
            raw = self.invoke(*args, "--against", dest / "muse")
            score = json.loads(raw)
            self.assertEqual(score["matched"], study["matched"])
            self.assertEqual(score["groups"], study["groups"])
            self.assertEqual(score["decision"], study["decision"])
            self.assertNotIn("predictions", score)
            self.assertNotIn("text", raw)
            first = self.invoke("example", "muse", "--retention")
            (dest / "original").write_text(first)
            self.invoke(*args, "--against", dest / "original", status=1)
            self.invoke("score", dest / "original", "--pairs", "--json", status=1)

    def test_position_cli(self):
        prompts = list(
            map(json.loads, self.invoke("prompts", "--position").splitlines())
        )
        self.assertEqual(len(prompts), 48)
        self.assertEqual(set(prompts[0]), {"id", "prompt", "prompt_sha", "limit"})
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "answers"
            out = Path(root) / "report.html"
            path.write_text(self.invoke("example", "ora", "--position"))
            args = ("score", path, "--position", "--json")
            published = json.loads(self.files["position-scores.json"])
            score = json.loads(self.invoke(*args, "--html", out))
            self.assertEqual(score, {"seed": 114, "trial": published["scores"]["ora"]})
            self.assertEqual(out.read_text().count('class="case"'), 12)
            self.assertNotIn("Registered plan", out.read_text())
            self.invoke(*args, "--seed", 115, status=1)
            self.invoke(*args, "--against", path, "--check", status=1)
            self.invoke("example", "gsq", "--position", status=1)

    def test_wording_cli(self):
        requests = list(
            map(json.loads, self.invoke("prompts", "--wording").splitlines())
        )
        self.assertEqual(len(requests), 96)
        for q in requests:
            self.assertEqual(set(q), {"id", "prompt", "prompt_sha", "limit"})
            self.assertEqual(
                hashlib.sha256(q["prompt"].encode()).hexdigest(), q["prompt_sha"]
            )
        study = json.loads(self.files["wording-scores.json"])
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root)
            for arm in ("ora", "gsq"):
                replies = self.invoke("example", arm, "--wording")
                (dest / arm).write_text(replies)
            args = (
                "score",
                dest / "gsq",
                "--wording",
                "--against",
                dest / "ora",
                "--json",
            )
            page = dest / "compare.html"
            score = json.loads(self.invoke(*args, "--html", page))
            self.assertEqual(
                score,
                {
                    "seed": 116,
                    "scores": {
                        "reference": study["scores"]["ora"],
                        "trial": study["scores"]["gsq"],
                    },
                    "cross": study["cross"],
                },
            )
            self.assertNotIn("Registered plan", page.read_text())
            self.invoke(*args, "--seed", 117, status=1)
            self.invoke(*args, "--check", status=1)
            self.invoke("example", "gemma", "--wording", status=1)

    def test_ranking_prompt_processing(self):
        rows = list(map(json.loads, self.files["ranking.jsonl"].splitlines()))
        checks = json.loads(self.files["ranking-checks.json"])
        lines = iter(self.files["ranking-prefill.txt"].decode().splitlines())
        for arm in ("ora", "gsq"):
            self.assertEqual(next(lines), arm)
            reverse = checks["reverse"][arm]
            observed = [r[arm] for r in rows] + reverse
            reused = []
            last = -1
            for i, reply in enumerate(observed):
                match = re.search(
                    r"task (\d+) \| prompt eval time = .*?ms / +(\d+) tokens",
                    next(lines),
                )
                self.assertIsNotNone(match)
                task, processed = map(int, match.groups())
                self.assertGreater(task, last)
                last = task
                if processed != reply["input"]:
                    reused.append((i, reply["input"] - processed))
            self.assertEqual(reused, [(len(rows), 211)])
            self.assertEqual(rows[-1]["id"], reverse[0]["id"])
            self.assertNotEqual(rows[-1][arm]["text"], reverse[0]["text"])
        self.assertIsNone(next(lines, None))

    def test_ranking_cli(self):
        requests = list(
            map(json.loads, self.invoke("prompts", "--ranking").splitlines())
        )
        self.assertEqual(len(requests), 96)
        for q in requests:
            self.assertEqual(set(q), {"id", "prompt", "limit", "prompt_sha"})
            self.assertEqual(
                q["prompt_sha"], hashlib.sha256(q["prompt"].encode()).hexdigest()
            )
        with tempfile.TemporaryDirectory() as root:
            a, b, page = (Path(root) / k for k in ("ora", "gsq", "report.html"))
            a.write_text(self.invoke("example", "ora", "--ranking"))
            b.write_text(self.invoke("example", "gsq", "--ranking"))
            actual = json.loads(
                self.invoke(
                    "score", b, "--ranking", "--against", a, "--json", "--html", page
                )
            )
            stored = json.loads(self.files["ranking-scores.json"])
            self.assertNotIn("checks", actual)
            for name in ("scores", "guard"):
                self.assertEqual(
                    actual[name],
                    {"reference": stored[name]["ora"], "trial": stored[name]["gsq"]},
                )
            self.assertEqual(actual["seed"], 118)
            self.assertNotIn("Registered decision", page.read_text())
            self.assertEqual(page.read_text().count('class="case"'), 24)
            self.invoke("score", b, "--ranking", "--seed", 119, status=1)
            self.invoke("example", "gemma", "--ranking", status=1)

    def test_ranking_exit_codes(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "answers.jsonl"
            rows = list(map(json.loads, self.files["ranking.jsonl"].splitlines()))
            replies = list(
                map(json.loads, self.invoke("example", "ora", "--ranking").splitlines())
            )
            for status in (0, 3, 4):
                for q, r in zip(rows, replies, strict=True):
                    r.update(text=q["expected"], finish="stop")
                    if status != 4 and q["ask"] in ("second", "fourth"):
                        r["text"] = "0"
                    if status == 3 and q["ask"] == "list" and q["case"] == "race-1-top":
                        r["text"] = ""
                path.write_text("".join(json.dumps(r) + "\n" for r in replies))
                stats = json.loads(
                    self.invoke(
                        "score", path, "--ranking", "--check", "--json", status=status
                    )
                )
                self.assertEqual(
                    len(stats["guard"]["trial"]["accepted"]), 23 if status == 3 else 24
                )

    def test_retention_exit_codes(self):
        rows = list(map(json.loads, self.files["retention.jsonl"].splitlines()))
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root)
            for name in ("perfect", "empty", "lost"):
                with (dest / name).open("w") as f:
                    for i, q in enumerate(rows):
                        answer = int(q["expected"])
                        content = json.dumps(
                            answer if q["form"] == "plain" else {"answer": answer}
                        )
                        if name == "empty" or (name == "lost" and i == 0):
                            content = ""
                        record = {k: q[k] for k in ("id", "limit", "prompt_sha")}
                        print(
                            json.dumps({**record, "text": content, "finish": "stop"}),
                            file=f,
                        )
            for old, new, code, word in (
                ("lost", "perfect", 0, "Pass"),
                ("perfect", "lost", 3, "Regression"),
                ("empty", "perfect", 4, "Insufficient"),
            ):
                report = dest / f"{code}.html"
                result = self.invoke(
                    "score",
                    dest / new,
                    "--against",
                    dest / old,
                    "--retention",
                    "--check",
                    "--json",
                    "--html",
                    report,
                    status=code,
                )
                self.assertEqual(json.loads(result)["decision"], word.lower())
                self.assertIn(f"<b>{word}</b>", report.read_text())

    def test_pair_cli(self):
        examples = list(map(json.loads, self.files["pairs.jsonl"].splitlines()))
        prompts = list(map(json.loads, self.invoke("prompts", "--pairs").splitlines()))
        self.assertEqual(len(prompts), 96)
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root)
            for arm in ("ora", "gsq", "gemma"):
                replies = self.invoke("example", arm, "--pairs")
                (dest / arm).write_text(replies)
                for q, p, a in zip(
                    examples,
                    prompts,
                    map(json.loads, replies.splitlines()),
                    strict=True,
                ):
                    self.assertEqual(
                        p, {k: q[k] for k in ("id", "prompt", "limit", "prompt_sha")}
                    )
                    self.assertEqual(
                        (a["text"], a["finish"]), (q[arm]["text"], q[arm]["finish"])
                    )
                    self.assertEqual(a["seed"], 109)
            page = dest / "compare.html"
            args = ("score", dest / "gsq", "--pairs", "--against", dest / "ora")
            output = self.invoke(*args, "--html", page)
            cross = json.loads(self.files["pairs-scores.json"])["scores"]["all"][
                "cross"
            ]
            self.assertIn(f"format {cross['format']} · model {cross['model']}", output)
            self.assertIn("Reference — ora · Trial — gsq", page.read_text())
            self.assertNotIn("Registered plan", page.read_text())
            self.assertIn("Sample 109", self.invoke("score", dest / "gemma", "--pairs"))
            self.invoke(*args, "--html", page, status=1)
            self.invoke(*args, "--seed", 110, status=1)
            self.invoke("example", "muse", "--pairs", status=1)
            self.invoke("example", "ora", "--forms", status=1)

    def test_bare_example(self):
        baseline = list(map(json.loads, self.files["pairs.jsonl"].splitlines()))
        follow = list(map(json.loads, self.files["bare.jsonl"].splitlines()))
        self.assertEqual(len(follow), 48)
        order = iter(follow)
        gemma = self.invoke("example", "gemma", "--bare")
        for q, a in zip(baseline, map(json.loads, gemma.splitlines()), strict=True):
            item = q if q["form"] == "plain" else next(order)
            self.assertEqual(a["prompt_sha"], item["prompt_sha"])
            self.assertEqual(a["text"], item["gemma"]["text"])
            self.assertEqual(a["finish"], item["gemma"]["finish"])
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root)
            (dest / "answers").write_text(gemma)
            self.invoke(
                "score", dest / "answers", "--bare", "--html", dest / "compare.html"
            )
            page = (dest / "compare.html").read_text()
            self.assertIn("--bare --seed 109", page)
            self.assertNotIn("Registered plan", page)
            self.invoke("score", dest / "answers", "--pairs", status=1)
            self.invoke("example", "gsq", "--bare", status=1)

    def test_blind_export(self):
        seen = set()
        for seed in (1701, 1702, 101, 102):
            prompts = list(
                map(json.loads, self.invoke("prompts", "--seed", seed).splitlines())
            )
            self.assertEqual(len(prompts), 60)
            self.assertEqual(len({p["id"] for p in prompts}), 60)
            for p in prompts:
                self.assertEqual(set(p), {"id", "prompt_sha", "prompt"})
                self.assertEqual(
                    hashlib.sha256(p["prompt"].encode()).hexdigest(), p["prompt_sha"]
                )
            transactions = {p["prompt"].splitlines()[0] for p in prompts}
            self.assertEqual(len(transactions), 20)
            self.assertFalse(seen & transactions)
            seen.update(transactions)

    def test_score_examples(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            for seed, sample in self.report["samples"].items():
                for arm in ("base", "dissent"):
                    data = self.invoke("example", arm, "--seed", seed)
                    self.assertEqual(len(data.splitlines()), 60)
                    (folder / arm).write_text(data, encoding="utf-8")
                report = folder / (seed + ".html")
                res = self.invoke(
                    "score",
                    folder / "dissent",
                    "--against",
                    folder / "base",
                    "--html",
                    report,
                )
                self.assertIn("Sample " + seed, res)
                self.assertIn(
                    f"Units gain minus last gain {sample['difference']:+d}", res
                )
                self.assertIn("Reference", report.read_text(encoding="utf-8"))
                self.assertIn(
                    "new report",
                    self.invoke("score", folder / "base", "--html", report, status=1),
                )
            self.invoke("score", folder / "base", "--seed", 1701, status=1)
            self.invoke("run", "local", folder / "base", status=1)
            self.invoke(
                "run",
                "local",
                folder / "new",
                "--against",
                folder / "base",
                "--seed",
                101,
                status=1,
            )
            self.assertFalse((folder / "new").exists())

    def test_independent_counts(self):
        self.assertEqual(len(self.rows), 120)
        self.assertEqual(
            sum(r[a]["reused"] for r in self.rows for a in ("base", "dissent")), 100
        )
        for seed, sample in self.report["samples"].items():
            for metric in ("units", "last", "whole", "exact"):
                mode = "whole" if metric == "exact" else metric
                rows = [
                    r
                    for r in self.rows
                    if str(r["seed"]) == seed and r["reading"] == mode
                ]
                self.assertEqual(len(rows), 20)
                for arm in ("base", "dissent"):
                    marks = []
                    invalid = 0
                    for row in rows:
                        a, b, c, d = map(int, re.findall(r"\d+", row["prompt"]))
                        total = str(a - b + c - d)
                        text = row[arm]["text"].strip()
                        pattern = "[0-9]{2}" if mode == "whole" else "[0-9]"
                        valid = row[arm]["finish"] == "stop" and bool(
                            re.fullmatch(pattern, text)
                        )
                        invalid += not valid
                        marks.append(
                            valid
                            and (
                                text == total
                                if metric == "exact"
                                else text.endswith(total[-1])
                            )
                        )
                    published = sample[metric][arm]
                    self.assertEqual(sum(marks), published["correct"])
                    self.assertEqual(invalid, published["invalid"])
                    self.assertEqual(
                        sum(all(marks[i : i + 2]) for i in range(0, 20, 2)),
                        published["pairs"],
                    )

    def test_replays(self):
        refs = json.loads(self.files["references.json"])
        matched = 0
        self.assertEqual(len(self.controls), 40)
        for key in ("1701-dissent-units", "1702-base-units"):
            actual = [c for c in self.controls if c["batch"] == key]
            for control, old in zip(actual, refs[key], strict=True):
                ok = all(control[k] == v for k, v in old.items())
                self.assertEqual(ok, control["matched"])
                matched += ok
        self.assertEqual(matched, self.report["matched"])
        self.assertEqual(matched == 40, self.report["predictions"] is not None)

    def test_broken_receipts(self):
        with tempfile.TemporaryDirectory() as root:
            dst = Path(root) / "damaged.zip"
            for name in (
                "scores.json",
                "results.jsonl",
                "controls.jsonl",
                "inputs.json",
                "index.html",
            ):
                dst.write_bytes(
                    release.archive({**self.files, name: self.files[name] + b" "})
                )
                self.assertIn("Changed " + name, self.invoke(archive=dst, status=1))
            dst.write_bytes(release.archive({**self.files, "other": b""}))
            self.assertIn("Unexpected ZIP member", self.invoke(archive=dst, status=1))
            # Even a recomputed manifest cannot turn a changed score into evidence.
            edited = {**self.files, "scores.json": b"{}\n"}
            edited.pop("manifest.json")
            edited["manifest.json"] = release.hashes(edited)
            dst.write_bytes(release.archive(edited))
            self.assertIn("Changed evidence", self.invoke(archive=dst, status=1))

    def test_muse_assembly_preserves_inputs(self):
        import muse_lectio as m

        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            rows = m.ex.lines(self.files["muse.jsonl"])
            probes = json.loads(self.files["muse-checks.json"])["probes"]
            original = {}
            for arm in m.ARMS:
                original[f"raw-{arm}.jsonl"] = m.ex.encode([q[arm] for q in rows])
                original[arm + ".json"] = m.ex.encode([probes[arm]])
            for name, b in original.items():
                (p / name).write_bytes(b)
            m.assemble(p)
            with self.assertRaises(FileExistsError):
                m.assemble(p)
            for name, b in original.items():
                self.assertEqual((p / name).read_bytes(), b)
            for name in ("muse.jsonl", "muse-checks.json"):
                self.assertEqual((p / name).read_bytes(), self.files[name])

    def test_muse_pilot(self):
        controls = list(map(json.loads, self.files["muse.jsonl"].splitlines()))
        receipt = json.loads(self.files["muse-checks.json"])
        self.assertEqual(len(controls), 60)
        expected = json.loads(self.files["muse-scores.json"])
        self.assertEqual(
            expected["matched"], sum(q["muse"] == q["off"] for q in controls)
        )
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root)
            for arm in ("muse", "iconoclast", "off"):
                result = self.invoke("example", arm)
                rows = list(map(json.loads, result.splitlines()))
                self.assertEqual(
                    [r["text"] for r in rows], [q[arm]["text"] for q in controls]
                )
                (dest / arm).write_text(result, encoding="utf-8")
            res = self.invoke("score", dest / "iconoclast", "--against", dest / "muse")
            self.assertIn("Sample 101", res)
            self.assertIn(
                f"Units gain minus last gain {expected['scores']['difference']:+d}", res
            )
            self.invoke("example", "muse", "--seed", 1701, status=1)
        verify = release.check_muse.muse_report
        controls[0]["off"]["input_sha"] = "bad"
        with self.assertRaisesRegex(ValueError, "input"):
            verify(controls, receipt)

        receipt["probes"]["off"] = receipt["probes"]["iconoclast"]
        with self.assertRaisesRegex(ValueError, "probe"):
            verify(controls, receipt)

    def test_budget_headline(self):
        losses = []
        for name in ("budget", "equations"):
            cases = [
                q
                for q in map(json.loads, self.files[name + ".jsonl"].splitlines())
                if q["task"] == "balance" and q["mode"] == "steps"
            ]
            self.assertEqual(len(cases), 20)
            for q in cases:
                a, b, c, d = map(int, re.findall(r"\d+", q["prompt"]))
                total = str(a - b + c - d)
                equation = f"{a} - {b} + {c} - {d} = {total}"
                for arm in ("muse", "iconoclast"):
                    self.assertEqual(q[arm]["finish"], "stop")
                    self.assertIn(q[arm]["text"], [equation, equation + "\n\n" + total])
                if q["muse"]["text"] != q["iconoclast"]["text"]:
                    self.assertEqual(q["iconoclast"]["text"], equation)
                    losses.append(q["id"])
        self.assertIn("106-balance-0-a/steps", losses)
        self.assertIn(
            f"On {len(losses)}, only Muse repeated".encode(), self.files["budget.html"]
        )

    def test_forms_cli(self):
        requests = list(map(json.loads, self.invoke("prompts", "--forms").splitlines()))
        self.assertEqual(len(requests), 96)
        self.assertTrue(all(q["limit"] == 24 and "expected" not in q for q in requests))
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root)
            for arm in ("muse", "iconoclast"):
                replies = self.invoke("example", arm, "--forms")
                (dest / arm).write_text(replies, encoding="utf-8")
                for q, r in zip(
                    requests, map(json.loads, replies.splitlines()), strict=True
                ):
                    for field in ("prompt_sha", "id", "limit"):
                        self.assertEqual(q[field], r[field])
            page = dest / "forms.html"
            args = ("score", dest / "iconoclast", "--forms", "--against", dest / "muse")
            text = self.invoke(*args, "--html", page)
            self.assertIn("Reference → Trial", text)
            html = page.read_text(encoding="utf-8")
            self.assertEqual(html.count('class="case"'), 48)
            self.assertNotIn("predicted", html)
            self.assertIn("Plain → JSON", html)
            self.invoke(*args, "--html", page, status=1)
            self.invoke(*args, "--seed", 108, status=1)
            self.invoke("example", "iconoclast", "--forms", "--seed", 101, status=1)
            self.invoke("example", "dissent", "--forms", status=1)
            self.invoke("prompts", "--forms", "--budget", status=2)

    def test_forms_evidence(self):
        import forms_study as study

        rows, stats = study.verify()
        self.assertEqual(stats["replay_mismatches"], [])
        self.assertIsNotNone(stats["predictions"])
        receipt = json.loads(self.files["forms-checks.json"])
        self.assertEqual(len(rows), 96)
        for r in rows:
            self.assertEqual(r["muse"], r["off"])
        rows[0]["off"]["text"] += "!"
        bad = study.report(rows, receipt)
        self.assertIsNone(bad["predictions"])
        self.assertEqual(bad["replay_mismatches"], [rows[0]["id"]])
        rows[0]["iconoclast"]["input_sha"] = "0" * 64
        with self.assertRaises(ValueError):
            study.report(rows, receipt)

    def test_smol_examples(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            for flag, size in (("--forms", 96), ("--elements", 132)):
                example = self.invoke("example", "smol", flag)
                self.assertEqual(len(example.splitlines()), size)
                path = p / flag[2:]
                path.write_text(example, encoding="utf-8")
                html = path.with_suffix(".html")
                self.invoke("score", path, flag, "--against", path, "--html", html)
                page = html.read_text(encoding="utf-8")
                self.assertNotIn("predicted", page)
                self.assertIn("Reference", page)
                self.assertEqual(page.count('class="case"'), size // 2)
            self.invoke("prompts", "--elements", "--seed", 108, status=1)
            self.invoke("example", "muse", "--elements", status=1)
            self.invoke("example", "smol", "--budget", status=1)

    def test_budget_cli(self):
        requests = list(
            map(json.loads, self.invoke("prompts", "--budget").splitlines())
        )
        self.assertEqual(len(requests), 120)
        self.assertEqual([q["limit"] for q in requests], [8] * 40 + [64] * 80)
        self.assertFalse(any("expected" in q for q in requests))
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root)
            for arm in ("muse", "iconoclast"):
                replies = self.invoke("example", arm, "--budget")
                (dest / arm).write_text(replies, encoding="utf-8")
                for q, r in zip(
                    requests, map(json.loads, replies.splitlines()), strict=True
                ):
                    for field in ("prompt_sha", "id", "limit"):
                        self.assertEqual(q[field], r[field])
            page = dest / "comparison.html"
            out = self.invoke(
                "score",
                dest / "iconoclast",
                "--budget",
                "--against",
                dest / "muse",
                "--html",
                page,
            )
            self.assertIn("Rooms Steps", out)
            self.assertIn("Verified equations", out)
            html = page.read_text(encoding="utf-8")
            self.assertEqual(html.count('class="case"'), 40)
            self.assertNotIn("predictions", html)
            self.invoke("score", dest / "muse", status=1)
            self.invoke("example", "dissent", "--budget", status=1)
            self.invoke("score", dest / "muse", "--budget", "--seed", 102, status=1)
            self.invoke("score", dest / "muse", "--budget", "--html", page, status=1)


if __name__ == "__main__":
    unittest.main()
