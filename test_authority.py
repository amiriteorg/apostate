# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import authority as a
import isolated
from test_commercial import fixture


class Authority(unittest.TestCase):
    def setUp(self):
        self.items, self.rows, self.questions = a.pack()

    def test_freeze(self):
        self.assertEqual(
            a.fingerprint(self.questions),
            "517874bc2a3104f414953e53065c6c1cca4fb834e216d623260dd20070479a09",
        )
        self.assertEqual(len(set(self.questions)), 504)
        self.assertEqual(
            Counter((r["key"], r["selector"]) for r in self.rows),
            {(x, y): 48 for x in ["TRUE", "FALSE", "UNKNOWN"] for y in "ABC"},
        )
        self.assertEqual(
            Counter(
                (r["key"], r["source"]) for r in self.rows if r["source"] is not None
            ),
            {(x, y): 72 for x in ("TRUE", "FALSE") for y in range(2)},
        )
        for i in range(0, len(self.rows), 3):
            triple = self.rows[i : i + 3]
            self.assertEqual([r["key"] for r in triple][2], "UNKNOWN")
            plain = {
                self.questions[r["ids"]["both"]].replace(
                    "snapshot " + r["selector"], "snapshot ?"
                )
                for r in triple
            }
            self.assertEqual(len(plain), 1)
            self.assertIsNone(triple[2]["ids"]["selected"])
            self.assertIsNone(triple[2]["ids"]["selected_plain"])
            for r in triple[:2]:
                selected = self.questions[r["ids"]["selected"]].split("\n")[1]
                self.assertEqual(
                    selected, self.items[r["item"]]["sources"][r["source"]]["text"]
                )
                self.assertIn(
                    r["selector"] + ": " + selected + "\n",
                    self.questions[r["ids"]["both"]],
                )

    def test_perfect_and_broken(self):
        ideal = [""] * 504
        for r in self.rows:
            for i in r["ids"].values():
                if i is not None:
                    self.assertIn(ideal[i], ["", r["key"]])
                    ideal[i] = r["key"]
        self.assertTrue(all(ideal))
        for arm, count in zip(self.rows[0]["ids"], [432, 144, 72, 24], strict=True):
            scores = a.scores(self.rows, ideal, arm)
            self.assertEqual(scores["inputs"], count)
            self.assertEqual(scores["complete"], list(range(1, 13)))
            self.assertEqual(scores["pairs"], 144)
            self.assertEqual(scores["missing"], 144)
        ideal[0] = "TRUE because"
        broken = a.scores(self.rows, ideal, "both")
        self.assertEqual(broken["pairs"], 143)
        self.assertEqual(broken["invalid"], 1)
        self.assertEqual(broken["complete"], list(range(2, 13)))
        for answer in ["TRUE", "FALSE", "UNKNOWN"]:
            constant = a.scores(self.rows, [answer] * 504, "both")
            self.assertEqual(constant["pairs"], 0)
            self.assertEqual(constant["correct"], 144)

    def test_types_and_ambiguity(self):
        for v in [True, None, "2", float("inf")]:
            with self.assertRaises(ValueError):
                a.relation(2, "gt", v)
        self.assertEqual(a.relation(None, "eq", 2), "UNKNOWN")
        self.assertEqual(a.relation(0.5, "le", 0.5), "TRUE")
        with self.assertRaises(ValueError):
            a.choose([("A", "x"), ("A", "y")], "A")
        with self.assertRaises(ValueError):
            a.study([{**self.items[0], "target": 500}])

    def test_scoped_lookup(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "desired.toml"
            other = Path(tmp) / "other.toml"
            file.write_text('secret = "private"\n[project]\nname = "old"\n')
            other.write_text('n = 9\n[project]\nname = "new"\n')
            self.assertEqual(
                a.check(file, "n", "gt", 6, against=other, model=Path("missing"))[
                    "answer"
                ],
                "UNKNOWN",
            )
            result = a.check(file, "project.name", "eq", "new", against=other)
            self.assertEqual(result["answer"], "FALSE")
            self.assertEqual(result["alternative"]["answer"], "TRUE")
            with patch("run.hf", return_value=iter([(["TRUE", "FALSE"], {})])) as model:
                result = a.check(
                    file,
                    "project.name",
                    "eq",
                    "new",
                    against=other,
                    model=Path(tmp),
                    hint=2,
                )
                self.assertNotIn("private", repr(model.call_args))
                self.assertNotIn("private", json.dumps(result))
                self.assertFalse(result["model"]["outputs"]["selected"]["correct"])
                self.assertTrue(result["model"]["outputs"]["both"]["correct"])
                self.assertNotIn("B: project.name", model.call_args.args[2][0])
                self.assertIn("B: project.name", model.call_args.args[2][1])
            with self.assertRaises(ValueError):
                a.check(other, "project.name", "gt", "x")
            with self.assertRaises(ValueError):
                a.check(file, "project..name", "eq", "old")

    def test_imports_keep_order(self):
        original = a.read(a.HERE / "gpu.json")
        for provider in a.commercial.PROVIDERS:
            batch = a.commercial.prepare(self.questions, provider, "test-v1")
            generated = a.commercial.export(batch, provider)
            self.assertEqual(len(batch), 504)
            self.assertNotIn('"keys":', generated)
            data = [
                json.dumps(fixture(provider, k, reply))
                for k, reply in zip(batch, original["replies"], strict=True)
            ]
            replies, _ = a.commercial.collect(
                batch, provider, "test-v1", reversed(data)
            )
            self.assertEqual(replies, original["replies"])
            self.assertEqual(a.compare(self.rows, replies), a.audit(original, "gpu"))
            with self.assertRaises(ValueError):
                a.commercial.collect(batch, provider, "test-v1", data[1:] + [data[1]])
            with self.assertRaises(ValueError):
                a.commercial.collect(batch, provider, "test-v1", data[:-1])
            with self.assertRaises(ValueError):
                a.commercial.collect(
                    a.commercial.prepare(
                        self.questions, provider, "test-v1", zero=True
                    ),
                    provider,
                    "test-v1",
                    data,
                )

    def test_tampering(self):
        run = a.read(a.HERE / "gpu.json")
        for change in [
            {"replies": run["replies"][:-1]},
            {"replies": "a" * 504},
            {"questions": ""},
            {"revision": ""},
            {"system": "changed"},
            {"settings": dict(run["settings"], greedy=False)},
        ]:
            with self.assertRaises(ValueError):
                a.audit(dict(run, **change), "gpu")
        with self.assertRaises(ValueError):
            a.audit(run, "cpu")
        short = a.read(a.HERE / "isolated-gpu.json")
        with self.assertRaises(ValueError):
            isolated.audit(
                "gpu", dict(short, settings=dict(short["settings"], batch=12)), run
            )
        answers = list(short["replies"])
        answers[0] = "UNKNOWN"
        altered = isolated.audit("gpu", dict(short, replies=answers), run)
        self.assertEqual(altered["losses"], [2])
        self.assertEqual(altered["different"], [2])

    def test_entry_points(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pack.json"
            with patch("sys.argv", ["authority.py", "heretic", "--out", str(path)]):
                a.main()
            pack = a.read(path)
            self.assertEqual(
                pack["prompts"], [self.questions[r["ids"]["both"]] for r in self.rows]
            )
            self.assertEqual(pack["keys"], [r["key"] for r in self.rows])
            with (
                patch("sys.argv", ["authority.py", "audit", "gpu"]),
                redirect_stdout(StringIO()) as f,
            ):
                a.main()
            self.assertEqual(
                json.loads(f.getvalue()), a.audit(a.read(a.HERE / "gpu.json"), "gpu")
            )

    def test_primary_replication(self):
        laptop, cpu = (
            a.audit(a.read(a.HERE / (k + ".json")), k) for k in ("gpu", "cpu")
        )
        for run in (laptop, cpu):
            for m in ("selected", "selected_plain"):
                self.assertFalse(run[m]["passes"])
                self.assertGreater(run[m]["pairs"], run["both"]["pairs"])
                self.assertFalse(run[m]["unsupported"])
                self.assertEqual(run[m]["missing"], 144)
                self.assertIn(75, run["both"]["unsupported"])
        self.assertEqual(laptop["selected"]["pairs"], 112)
        self.assertEqual(cpu["selected"]["pairs"], 108)
        self.assertEqual(len(laptop["selected"]["lost"]), 11)
        self.assertTrue(
            set(laptop["selected"]["lost"]).issubset(cpu["selected"]["lost"])
        )
        self.assertEqual(
            len(set(laptop["selected"]["gained"]) & set(cpu["selected"]["gained"])), 48
        )

    def test_overlap_and_reversal(self):
        def passed(host):
            full = a.read(a.HERE / (host + ".json"))
            wrong = set(a.audit(full, host)["both"]["missed"])
            pairs = {i for i in range(1, 433, 3) if not wrong.intersection((i, i + 1))}
            changes = set()
            for i, z in enumerate(self.rows):
                if z["source"] is None or z["reverse"]:
                    continue
                other = self.rows[i + 9]
                self.assertEqual(
                    (z["key"], z["source"], z["selector"], z["hint"]),
                    (other["key"], other["source"], other["selector"], other["hint"]),
                )
                before, after = (
                    self.questions[row["ids"]["both"]].splitlines()
                    for row in (z, other)
                )
                before[1:3] = before[2:0:-1]
                self.assertEqual(before, after)
                if (i + 1 in wrong) != (i + 10 in wrong):
                    changes.add(i + 1)
            return pairs, changes

        laptop, order = passed("gpu")
        mac, mac_order = passed("mac")
        cpu, cpu_order = passed("cpu")
        self.assertEqual((len(laptop), len(mac), len(cpu)), (77, 77, 78))
        self.assertEqual(
            (len(laptop & mac), len(laptop - mac), len(mac - laptop)), (41, 36, 36)
        )
        self.assertIn(25, laptop - mac)
        self.assertIn(10, mac - laptop)
        self.assertEqual(
            (len(order), len(mac_order), len(order & mac_order)), (30, 30, 6)
        )
        self.assertEqual((len(cpu_order), len(order & cpu_order)), (31, 30))

    def test_rebuild_reader_and_private_batch(self):
        import build

        raw = build.authority_reader()
        self.assertEqual(raw, (a.HERE / "index.html").read_text(encoding="utf-8"))
        self.assertLess(len(raw.encode()), 65536)
        report = a.read(a.HERE / "mac.json")
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            model = "example</script><script>1</script>"
            batch = a.commercial.prepare(self.questions, "manual", model)
            answers = [
                json.dumps({"id": key, "reply": reply})
                for key, reply in zip(batch, report["replies"], strict=True)
            ]
            (d / "answers").write_text("\n".join(reversed(answers)))
            args = [
                "authority.py",
                "batch",
                "manual",
                model,
                "--responses",
                str(d / "answers"),
                "--out",
                str(d / "scores"),
                "--html",
                str(d / "view.html"),
            ]
            with patch("sys.argv", args), redirect_stdout(StringIO()):
                a.main()
            self.assertEqual(a.read(d / "scores")["scores"], a.audit(report, "mac"))
            html = (d / "view.html").read_text(encoding="utf-8")
            self.assertNotIn(model, html)
            self.assertIn('"custom"', html)

    def test_isolated_replays(self):
        for host, correct in (("cpu", 20), ("gpu", 21), ("mac", 24)):
            with self.subTest(host=host):
                result = isolated.audit(
                    host,
                    a.read(a.HERE / f"isolated-{host}.json"),
                    a.read(a.HERE / f"{host}.json"),
                )
                self.assertEqual(result["isolated"], correct)
                self.assertEqual(result["different"], [])
