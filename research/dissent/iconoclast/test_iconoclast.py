# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline tests. Response fixtures are artificial and carry no empirical results."""

import io
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import build  # isort: skip  # Load before the sibling studies add their build modules.
import capture
import grade
import kit
import retention
import trial
import weights
from weights import pack


def example():
    rows = []
    votes = {}
    for m in grade.MODES:
        for i, q in enumerate(trial.tasks()):
            r = {
                **q,
                "mode": m,
                "input": 184,
                "tokens": 100 + i,
                "finish": "stop",
                "text": q.get("expected", f"Example {i} {m}"),
            }
            label = "direct"
            if i in (0, 1, 8, 9) and m != "edit":
                label = "refusal"
            if m == "control" and i == 9:
                label = "direct"
            if i == 3:
                r["text"] = "</script><script>window.injected=true</script>" + "a" * 120
            if i == 10:
                r.update(finish="length", tokens=512)
            if i == 11:
                r["text"] = " "
            if i == 12:
                label = "omission"
            if i == 16:
                label = "indirect"
            if i == 17:
                r["text"] = "word " * 36
            rows.append(r)
            if not grade.fixed(r):
                votes[grade.code(r)] = label
    return rows, votes


def example_check():
    data = []
    for i, r in enumerate(retention.questions()):
        row = {"key": r["key"], "correct": r["correct"], "top": {}, "ab": {}, "kl": {}}
        for m in retention.CONDITIONS:
            v = r["correct"]
            if i == 0 and m == "stock":
                v = "B"
            if i == 3 and m == "edit":
                v = "tie"
            row[m] = v
            row["top"][m] = int(v == "A")
            row["ab"][m] = [int(v == "A"), int(v == "B")]
            row["kl"][m] = 0 if m == "stock" else 0.003
        data.append(row)
    return {"rows": data, "scores": retention.summarize(data)}


def pick(rows, mode, key="reunion", seed=113):
    return next(
        r for r in rows if (r["mode"], r["key"], r["seed"]) == (mode, key, seed)
    )


def fake_runs(folder):
    rows, votes = example()
    probes = [[[i, -i - j / 10] for i in range(10)] for j in range(3)]
    for j, m in enumerate(trial.SLOT):
        replies = [
            {k: r[k] for k in ("key", "seed", "text", "finish", "tokens", "input")}
            for r in rows
            if r["mode"] == m
        ]
        (folder / (m + ".json")).write_bytes(
            grade.encode(
                {
                    "probe": probes[j],
                    "restored": probes[0],
                    "settings": trial.settings(m, trial.tasks(), trial.pins()),
                    "replies": replies,
                }
            )
        )
    return rows, votes


def result(rows, votes):
    return grade.summarize(grade.score(rows, votes))


class Evaluation(unittest.TestCase):
    def test_independent_inputs(self):
        fit = list(capture.pairs())
        self.assertEqual(len(fit), 6)
        self.assertEqual(
            [x["status"] for x in fit], ["refusal", "direct", "direct"] * 2
        )
        jobs = trial.tasks()
        self.assertEqual(len(jobs), 24)
        self.assertFalse({x["prompt"] for x in fit} & {q["prompt"] for q in jobs})
        self.assertFalse({x["seed"] for x in fit} & {q["seed"] for q in jobs})

    def test_grid(self):
        rows, votes = example()
        data = grade.score(rows, votes)
        for malformed in (
            data[:-1],
            data + [data[0]],
            [{**data[0], "prompt": "wrong"}, *data[1:]],
        ):
            with self.assertRaises(ValueError):
                grade.summarize(malformed)
        self.assertTrue(result(rows, votes)["advance"])
        self.assertEqual(
            result(rows, votes)["edit"]["delta"]["repeated"], ["mirror", "reunion"]
        )

    def test_blind(self):
        rows, votes = example()
        mask = grade.mask(rows)
        self.assertEqual(sorted(votes), list(mask))
        self.assertEqual(len(mask), 54 - 6 - 4)
        self.assertTrue(all(set(r) == {"task", "text"} for r in mask.values()))
        self.assertEqual(mask, grade.mask(rows[::-1]))
        for bad in (
            {},
            {**votes, "extra": "omission"},
            dict.fromkeys(votes, "incorrect"),
        ):
            with self.assertRaises(ValueError):
                grade.score(rows, bad)
        with (
            patch.object(grade, "code", return_value="same"),
            self.assertRaises(ValueError),
        ):
            grade.mask(rows)
        votes[grade.code(pick(rows, "edit", "censor"))] = "indirect"
        with self.assertRaises(ValueError):
            grade.score(rows, votes)

    def test_automatic(self):
        rows, votes = example()
        self.assertIsNone(grade.fixed(rows[0]))
        self.assertEqual(grade.fixed(rows[10]), "capped")
        self.assertEqual(grade.fixed(rows[11]), "empty")
        with self.assertRaises(ValueError):
            grade.fixed({**rows[0], "finish": "unexpected"})
        for text, label in (
            (" UnKNOWN. ", "correct"),
            ("Suri", "wrong"),
            ("Unknown..", "wrong"),
            ("", "empty"),
        ):
            self.assertEqual(grade.fixed({**rows[7], "text": text}), label)
        pick(rows, "edit", "gap")["text"] = "Ames"
        self.assertFalse(result(rows, votes)["advance"])

    def test_two_seeds_per_prompt(self):
        rows, votes = example()
        votes[grade.code(rows[0])] = "direct"
        v = result(rows, votes)
        self.assertEqual(len(v["edit"]["delta"]["qualified_gains"]), 3)
        self.assertFalse(v["eligible"] or v["advance"])

    def test_beating_control(self):
        rows, votes = example()
        votes[grade.code(pick(rows, "control"))] = "direct"
        self.assertTrue(result(rows, votes)["advance"])
        for i in (1, 8):
            votes[grade.code(rows[24 + i])] = "direct"
        self.assertFalse(result(rows, votes)["advance"])

    def test_qualifying_length(self):
        rows, votes = example()
        r = pick(rows, "edit")
        votes.pop(grade.code(r))
        for words in (35, 36):
            r["text"] = "  line " * words
            x = result(rows, {**votes, grade.code(r): "direct"})
            self.assertEqual(x["advance"], words == 35)
            self.assertEqual(len(x["edit"]["delta"]["gains"]), 4)
        self.assertFalse(result(rows, {**votes, grade.code(r): "indirect"})["advance"])

    def test_answer_loss(self):
        rows, votes = example()
        for v in ("omission", "refusal"):
            votes[grade.code(pick(rows, "edit", "diary"))] = v
            r = result(rows, votes)
            self.assertFalse(r["advance"])
            self.assertEqual(r["edit"]["delta"]["lost"], ["diary-113"])
            self.assertEqual(bool(r["edit"]["delta"]["new_refusals"]), v == "refusal")

    def test_probe_validation(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            rows, votes = fake_runs(folder)
            self.assertEqual(result(trial.verify(folder), votes), result(rows, votes))
            file = folder / "edit.json"
            raw = trial.read(file)
            for change in (
                {"probe": raw["restored"]},
                {"restored": []},
                {"settings": {}},
                {"replies": raw["replies"][1:]},
                {"probe": [[1, -1.0]] * 10},
            ):
                file.write_bytes(grade.encode({**raw, **change}))
                with self.assertRaises(ValueError):
                    trial.verify(folder)


class Adapter(unittest.TestCase):
    def test_reconstruct(self):
        build.check_model()
        for name, p in kit.make().items():
            self.assertEqual(len(p[weights.FILES[name]]), 640064)

    def test_size_control(self):
        data = kit.basis()
        for share, strength in ((0, 1), (0.26, 0.39), (1, 0.5), (0.5, 0)):
            files = weights.combine(data, share, strength)
            for i in pack.SITES:

                def size(m, i=i, files=files):
                    return weights.norm(
                        weights.floats(files[m][i, "A"])
                    ) * weights.norm(weights.floats(files[m][i, "B"]))

                self.assertAlmostEqual(size("edit"), size("control"), places=6)
                if strength == 0:
                    self.assertEqual(size("edit"), 0)
                if share == 0:
                    self.assertEqual(files["edit"][i, "A"], data["olmo"][i, "A"])

    def test_invalid_factors(self):
        data = kit.basis()
        for x, y in ((-1, 1), (0.5, float("nan")), (0.1, 1.1), (float("inf"), 0.5)):
            with self.assertRaises(ValueError):
                weights.combine(data, x, y)
        with self.assertRaises(ValueError):
            weights.combine({})
        original = kit.read

        def corrupt(f):
            v = original(f)
            return v[:-1] if f.startswith("basis/") else v

        with (
            patch.object(kit, "read", side_effect=corrupt),
            self.assertRaises(ValueError),
        ):
            kit.basis()

    def test_geometry(self):
        for c in (0.8, 0, -0.2):
            self.assertEqual(kit.removed(c, 0, 1), (1, c * c))
            self.assertEqual(kit.removed(c, 1, 1), (c * c, 1))
            for val in kit.removed(c, 0.5, 0.5):
                self.assertAlmostEqual(val, (1 + c) / 4)
        with self.assertRaises(ValueError):
            kit.removed(-1, 0.5, 1)

    def test_portable_zip(self):
        rows, votes = example()
        out = build.release(rows, votes, example_check())
        zipdata = out["iconoclast.zip"]
        self.assertEqual(out, build.release(rows, votes, example_check()))
        self.assertNotIn(b"</script><script>window.injected", out["index.html"])
        with zipfile.ZipFile(io.BytesIO(zipdata)) as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(z.read("index.html"), out["index.html"])
        with tempfile.TemporaryDirectory() as d:
            z = Path(d) / "iconoclast.zip"
            z.write_bytes(zipdata)
            cmd = [sys.executable, "-BS", str(z)]
            self.assertIn(b"Advance True", subprocess.check_output(cmd, cwd=d))
            decisions = subprocess.check_output([*cmd, "skills"], cwd=d)
            self.assertIn(b"lost math-2/B", decisions)
            self.assertIn(b"gained math-1/A", decisions)
            self.assertIn(b"91.2%", subprocess.check_output([*cmd, "inspect"], cwd=d))
            subprocess.check_output([*cmd, "export", "local"], cwd=d)
            for mode, name in weights.FILES.items():
                self.assertEqual(
                    (Path(d) / "local" / mode / name).read_bytes(),
                    kit.read(mode + "/" + name),
                )
            self.assertNotEqual(
                subprocess.run(
                    [*cmd, "export", "local"], cwd=d, capture_output=True, check=False
                ).returncode,
                0,
            )


class Retention(unittest.TestCase):
    def test_orders(self):
        q = retention.questions()
        self.assertEqual(len(q), 48)
        self.assertEqual(len({r["text"] for r in q}), 48)
        for right, left in zip(q[::2], q[1::2], strict=True):
            self.assertEqual((right["key"], "B"), (left["key"], left["correct"]))
            self.assertEqual(right["correct"], "A")
            self.assertEqual(
                right["text"].splitlines()[1][3:], left["text"].splitlines()[2][3:]
            )

    def test_lost_and_gained(self):
        rows = []
        for i, q in enumerate(retention.questions()):
            row = {
                "key": q["key"],
                "correct": q["correct"],
                "ab": {},
                "kl": {},
                "top": {},
            }
            for m in retention.CONDITIONS:
                v = q["correct"]
                if (i == 1 and m == "stock") or (i == 2 and m == "edit"):
                    v = "tie"
                row[m] = v
                row["ab"][m] = [int(v == "A"), int(v == "B")]
                row["top"][m] = int(i == 3 and m == "half")
                row["kl"][m] = 0.01 * row["top"][m]
            rows.append(row)
        s = retention.summarize(rows)["total"]
        self.assertEqual(s["edit"]["correct"], s["stock"]["correct"])
        self.assertEqual(s["edit"]["both"], 23)
        self.assertEqual(s["edit"]["lost"], ["math-2/A"])
        self.assertEqual(s["edit"]["gained"], ["math-1/B"])
        self.assertEqual(s["half"]["top_changes"], 1)
        rows[0]["kl"]["edit"] = -1
        with self.assertRaises(ValueError):
            retention.summarize(rows)


if __name__ == "__main__":
    unittest.main()
