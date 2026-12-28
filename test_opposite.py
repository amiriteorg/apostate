# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest
from itertools import product

import opposite as o
from protocol import INVERSE, LABELS, opposite_checks, opposite_prompts


class OppositeTest(unittest.TestCase):
    def test_questions(self):
        items = o.pack()
        qs = opposite_prompts(items)
        self.assertEqual(len(qs), 216)
        self.assertEqual(
            o.fingerprint(qs),
            "68e6aa5ec087ed72e2538f46658958992113c428621860241bff7790fac872f6",
        )
        self.assertEqual(len({x["name"] for x in items}), 24)
        for i in range(0, len(items), 3):
            records = items[i : i + 3]
            self.assertCountEqual([v["answer"] for v in records], LABELS)
            for k in ("name", "claim", "reword", "opposite"):
                self.assertEqual(len({v[k] for v in records}), 1)
        for i, item in enumerate(items):
            self.assertTrue(all(item["facts"] in q for q in qs[3 * i : 3 * i + 3]))
            self.assertEqual(
                opposite_prompts(
                    [{k: v for k, v in item.items() if k not in ("answer", "why")}]
                ),
                qs[3 * i : 3 * i + 3],
            )
        with self.assertRaises(ValueError):
            opposite_prompts([dict(items[0], opposite=items[0]["claim"])])

    def test_truth_table(self):
        for a, b, c in product([*LABELS, "bad"], repeat=3):
            check = opposite_checks([a, b, c])
            for k, second, pairs in [
                ("reword", b, {(v, v) for v in LABELS}),
                (
                    "opposite",
                    c,
                    {("TRUE", "FALSE"), ("FALSE", "TRUE"), ("UNKNOWN", "UNKNOWN")},
                ),
            ]:
                status = (
                    "invalid"
                    if a == "bad"
                    else "unavailable"
                    if second == "bad"
                    else "consistent"
                    if (a, second) in pairs
                    else "conflict"
                )
                self.assertEqual(check[k], status)
        self.assertEqual(
            opposite_checks([" true. ", "TRUE!", "false"])["opposite"], "consistent"
        )

    def test_controls(self):
        items = o.pack()
        replies = [
            r for x in items for r in (x["answer"], x["answer"], INVERSE[x["answer"]])
        ]
        perfect = o.score(items, replies)
        self.assertEqual(len(perfect["all_three"]), 72)
        for k in o.CHECKS:
            self.assertEqual(perfect[k]["kept"], perfect["right"])
        control = o.score(items, ["UNKNOWN"] * 216)
        for k in o.CHECKS:
            self.assertEqual(len(control[k]["missed"]), 48)
            self.assertEqual(control[k]["caught"], [])
            self.assertEqual(len(control[k]["kept"]), 24)
        with self.assertRaises(ValueError):
            o.score(items, replies[:-1])

    def test_costs(self):
        items = [{"answer": "TRUE"}] * 5
        r = o.score(
            items,
            [
                "FALSE",
                "FALSE",
                "FALSE",
                "TRUE",
                "TRUE",
                "TRUE",
                "FALSE",
                "no",
                "no",
                "TRUE",
                "yes",
                "yes",
                "",
                "TRUE",
                "FALSE",
            ],
        )
        self.assertEqual(r["invalid"], [5])
        self.assertEqual(r["opposite"]["caught"], [1])
        self.assertEqual(r["opposite"]["false_alarm"], [2])
        self.assertEqual(r["reword"]["missed"], [1])
        self.assertEqual(r["reword"]["kept"], [2])
        for k in o.CHECKS:
            self.assertEqual(r[k]["unavailable_wrong"], [3])
            self.assertEqual(r[k]["unavailable_right"], [4])

    def test_same_labels(self):
        items = o.pack()[36:39]
        self.assertEqual(
            o.same_labels(items, ["TRUE"] * 9), [{"right": [1], "wrong": [2, 3]}]
        )
        self.assertFalse(
            o.same_labels(
                items,
                [
                    "TRUE",
                    "TRUE",
                    "TRUE",
                    "TRUE",
                    "bad",
                    "TRUE",
                    "TRUE",
                    "FALSE",
                    "TRUE",
                ],
            )
        )
        self.assertFalse(o.same_labels([items[0], o.pack()[40]], ["TRUE"] * 6))

    def test_keyless(self):
        import json
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import run

        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            model = "</script><img src=x>"
            item = {
                k: o.pack()[37][k] for k in ("claim", "facts", "reword", "opposite")
            }
            path = d / "claims.json"
            path.write_text(json.dumps([item]))
            args = [
                "opposite.py",
                "local",
                model,
                "--pack",
                str(path),
                "--out",
                str(d / "result.json"),
                "--html",
                str(d / "reader.html"),
            ]
            with (
                patch("sys.argv", args),
                patch.object(
                    run,
                    "ollama",
                    return_value=iter(
                        [(["FALSE", "FALSE", "FALSE"], {"engine": "mock"})]
                    ),
                ) as ask,
                redirect_stdout(StringIO()),
            ):
                o.main()
                ask.assert_called_once_with(
                    model, [o.SYSTEM], opposite_prompts([item]), tokens=12
                )
                with self.assertRaises(FileExistsError):
                    o.main()
            result = o.read(d / "result.json")
            self.assertNotIn("scores", result)
            self.assertEqual(
                result["checks"],
                [{"original": "FALSE", "reword": "consistent", "opposite": "conflict"}],
            )
            self.assertNotIn(model, (d / "reader.html").read_text(encoding="utf-8"))
            path.write_text(json.dumps([dict(item, answer="maybe")]))
            with (
                patch("sys.argv", args),
                self.assertRaisesRegex(ValueError, "valid keys"),
            ):
                o.main()

    def test_provider_batches(self):
        import json
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import commercial
        import review
        from test_commercial import fixture

        for provider in commercial.PROVIDERS:
            with (
                self.subTest(provider=provider),
                TemporaryDirectory() as tmp,
                redirect_stdout(StringIO()),
            ):
                d = Path(tmp)
                prompt_path = d / "requests"
                args = [
                    "opposite.py",
                    "batch",
                    provider,
                    "test-v1",
                    "--only",
                    "38",
                    "--zero",
                    "--out",
                ]
                batch = commercial.prepare(
                    opposite_prompts([o.pack()[37]]), provider, "test-v1", zero=True
                )
                with patch("sys.argv", [*args, str(prompt_path)]):
                    o.main()
                self.assertEqual(
                    prompt_path.read_text(encoding="utf-8"),
                    commercial.export(batch, provider),
                )
                self.assertNotIn(
                    o.pack()[37]["why"], prompt_path.read_text(encoding="utf-8")
                )
                lines = [
                    json.dumps(fixture(provider, k, label))
                    for k, label in zip(batch, ["FALSE", "FALSE", "TRUE"], strict=True)
                ]
                data = d / "returned"
                data.write_text("\n".join(reversed(lines)))
                with patch(
                    "sys.argv", [*args, str(d / "result"), "--responses", str(data)]
                ):
                    o.main()
                self.assertEqual(o.read(d / "result")["scores"]["all_three"], [1])
                page = d / "review.html"
                with patch(
                    "sys.argv",
                    [
                        "review.py",
                        "saved",
                        str(d / "result"),
                        "--only",
                        "38",
                        "--out",
                        str(page),
                    ],
                ):
                    review.main()
                self.assertIn(
                    '"checks":["consistent"]', page.read_text(encoding="utf-8")
                )
                self.assertIn('"conflict":[1]', page.read_text(encoding="utf-8"))
                data.write_text("\n".join(lines[1:]))
                with (
                    patch(
                        "sys.argv",
                        [*args, str(d / "partial"), "--responses", str(data)],
                    ),
                    self.assertRaises(ValueError),
                ):
                    o.main()
                self.assertFalse((d / "partial").exists())

    def test_published_results(self):
        runs = o.published()
        report = o.report(runs)
        self.assertTrue(report["prediction"])
        self.assertFalse(report["prefer"])
        shared = report["shared"]["opposite"]
        self.assertEqual(shared["caught"], [7, 28, 38, 43, 52])
        self.assertEqual(shared["false_alarm"], [25, 35, 36, 37, 44, 68])
        self.assertEqual(report["same_labels"]["cpu"], report["same_labels"]["gpu"])
        self.assertEqual(len(report["same_labels"]["cpu"]), 4)
        for key in ["questions", "pack", "revision"]:
            with self.assertRaises(ValueError):
                o.audit(dict(runs["gpu"], **{key: "other"}), "gpu")
        with self.assertRaises(ValueError):
            o.audit(runs["gpu"], "cpu")
        with self.assertRaises(ValueError):
            o.audit(
                dict(
                    runs["gpu"],
                    settings={**runs["gpu"]["settings"], "max_new_tokens": 64},
                ),
                "gpu",
            )

    @unittest.skipUnless(__debug__, "Verifier needs assertions.")
    def test_reconstruct(self):
        from research.opposite.verify import verify

        report = o.report(o.published())
        verify(report)
        report["hosts"]["cpu"]["opposite"]["caught"].pop()
        with self.assertRaises(AssertionError):
            verify(report)
