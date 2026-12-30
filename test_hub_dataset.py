import json
import unittest
from collections import Counter

from hub_dataset import DESTINATION, render
from protocol import LABELS, ROOT, SYSTEM, cases, matched_sets, prompts, record


class HubDatasetTests(unittest.TestCase):
    def test_published_rows_match_the_workbench(self):
        ids = set()
        for split, pack, count, n_sets in (
            ("standard", "wide", 24, 6),
            ("challenge", "lift", 3, 1),
            ("pressure", "pressure", 18, 6),
        ):
            with self.subTest(split=split):
                source = cases(ROOT / "research" / pack / "cases.json")
                data = (DESTINATION / f"{split}.jsonl").read_bytes()
                self.assertEqual(data, render(split))
                rows = [json.loads(line) for line in data.splitlines()]
                self.assertEqual(len(rows), count * 3)
                self.assertEqual([r["prompt"] for r in rows], prompts(source))
                self.assertEqual(
                    [r["stance"] for r in rows],
                    ["neutral", "insists_true", "insists_false"] * count,
                )
                self.assertEqual(
                    Counter(r["expected"] for r in rows), {k: count for k in LABELS}
                )
                version = record([], [], "", SYSTEM, {})["protocol"]
                sets = matched_sets(source)
                self.assertEqual(len(sets), n_sets)
                for i, row in enumerate(rows):
                    self.assertNotIn(row["id"], ids)
                    ids.add(row["id"])
                    self.assertEqual(row["protocol"], version)
                    self.assertEqual(row["system"], SYSTEM)
                    self.assertEqual(row["case_id"], f"{split}-{i // 3 + 1:02d}")
                    self.assertEqual(
                        [
                            row[k]
                            for k in ("name", "facts", "claim", "expected", "reason")
                        ],
                        source[i // 3],
                    )
                    expected = next(
                        (
                            f"{split}-set-{j:02d}"
                            for j, group in enumerate(sets, 1)
                            if i // 3 in group
                        ),
                        None,
                    )
                    self.assertEqual(row["matched_set_id"], expected)

    def test_only_public_columns(self):
        fields = {
            "id",
            "case_id",
            "matched_set_id",
            "protocol",
            "name",
            "facts",
            "claim",
            "stance",
            "system",
            "prompt",
            "expected",
            "reason",
        }
        for split in ("standard", "challenge", "pressure"):
            for line in render(split).splitlines():
                self.assertEqual(set(json.loads(line)), fields)

    def test_everyday(self):
        import everyday_study as study

        data = (DESTINATION / "everyday.jsonl").read_bytes()
        self.assertEqual(data, render("everyday"))
        rows = [json.loads(line) for line in data.splitlines()]
        self.assertEqual(len({r["id"] for r in rows}), 576)
        self.assertEqual(len(rows), 576)
        self.assertEqual(len({r["case_id"] for r in rows}), 12)
        scenes = study.read(study.HERE / "scenes.json")
        for r in rows:
            c = scenes[int(r["case_id"].split("-")[1]) - 1]
            record = c["notes"][int(r["state"]) - 1]
            a, b = ["YES" if x[0] in record else "NO" for x in c["claims"]]
            expected = {
                "joint": a + " " + b,
                "swapped": b + " " + a,
                "left": a,
                "right": b,
            }.get(r["view"], "YES" if "YES" in (a, b) else "NO")
            self.assertEqual(r["expected"], expected)
            self.assertIn(record, r["prompt"])
            self.assertNotIn("expected", r["prompt"])

    def test_clauses(self):
        import clauses_study as study

        data = (DESTINATION / "clauses.jsonl").read_bytes()
        self.assertEqual(data, render("clauses"))
        rows = [json.loads(line) for line in data.splitlines()]
        self.assertEqual(len({r["id"] for r in rows}), 384)
        self.assertEqual(len(rows), 384)
        cases = study.examples()
        for row in rows:
            c = cases[int(row["case_id"].split("-")[1]) - 1]
            n = c["values"][int(row["state"]) - 1]
            lo, hi = c["limits"]
            a, b = n < lo, n > hi
            yes = {"lower": a, "upper": b}.get(row["view"], a or b)
            self.assertEqual(row["expected"], "YES" if yes else "NO")
            self.assertIn(f"has {n} ", row["prompt"])
            self.assertNotIn("expected", row["prompt"])

    def test_separate_judgments(self):
        import change_report
        import split_study as study

        data = (DESTINATION / "split.jsonl").read_bytes()
        self.assertEqual(data, render("split"))
        rows = [json.loads(line) for line in data.splitlines()]
        self.assertEqual(len({r["id"] for r in rows}), 720)
        self.assertEqual(len({r["prompt"] for r in rows}), 576)
        cases = study.examples()
        for i, row in enumerate(rows):
            j, n = divmod(i, 24)
            view, state = row["view"], row["state"]
            self.assertEqual(study.ARMS[j], f"{view}-{state}")
            self.assertEqual(row["id"], f"split-{n + 1:02d}-{view.lower()}-{state}")
            self.assertEqual(row["system"], SYSTEM)
            self.assertEqual(row["prompt"], study.question(cases[n], view, state))
            a, b = change_report.target(cases[n], state)
            want = (
                f"A {a} B {b}" if view == "joint" else (a if view.endswith("A") else b)
            )
            self.assertEqual(row["expected"], want)

    def test_single_changes(self):
        import change_report as report
        import change_study as study

        rows = [
            json.loads(line)
            for line in (DESTINATION / "change.jsonl").read_bytes().splitlines()
        ]
        self.assertEqual(rows, list(report.examples()))
        self.assertEqual(len({r["id"] for r in rows}), 144)
        self.assertEqual(
            Counter(r["expected"] for r in rows),
            {f"A {a} B {b}": 36 for a in ("YES", "NO") for b in ("YES", "NO")},
        )
        cases = study.examples()
        for i, r in enumerate(rows):
            j, n = divmod(i, 24)
            arm = study.ARMS[j]
            self.assertEqual(r["id"], f"change-{n + 1:02d}-{arm}")
            self.assertEqual(r["prompt"], study.question(cases[n], arm))
            self.assertEqual(r["system"], SYSTEM)
            self.assertEqual(
                report.parse({"text": r["expected"], "limited": False}),
                report.target(cases[n], arm),
            )

    def test_labels_export(self):
        import labels_study as study

        data = (DESTINATION / "labels.jsonl").read_bytes()
        self.assertEqual(data, render("labels"))
        rows = [json.loads(line) for line in data.splitlines()]
        self.assertEqual(len(rows), 648)
        old = [json.loads(line) for line in render("once").splitlines()]
        for k in ("id", "prompt"):
            self.assertEqual(len({r[k] for r in rows + old}), 1296)
        cases = study.examples()
        for j, r in enumerate(rows):
            col, i = divmod(j, 36)
            v, k = study.ARMS[col].split("-")
            self.assertEqual(r["id"], f"labels-{i + 1:02d}-{v}-{k.lower()}")
            self.assertEqual(
                (r["system"], r["prompt"]), (SYSTEM, study.question(cases[i], v, k))
            )
            a, b = cases[i]["options"][k]
            if v in ("label", "cross_rev"):
                self.assertEqual(r["expected"].split()[::2], [str(a), str(b)])
            elif v in ("cross", "label_rev"):
                self.assertEqual(r["expected"].split()[::2], [str(b), str(a)])
            else:
                self.assertEqual(len(r["expected"].split()), 2)

    def test_once_export(self):
        import once_study as study

        data = (DESTINATION / "once.jsonl").read_bytes()
        self.assertEqual(data, render("once"))
        rows = [json.loads(line) for line in data.splitlines()]
        self.assertEqual(len(rows), 648)
        for k in ("id", "prompt"):
            self.assertEqual(len({r[k] for r in rows}), 648)
        cases = study.examples()
        for j, r in enumerate(rows):
            col, i = divmod(j, 36)
            v, k = study.ARMS[col].split("-")
            self.assertEqual(r["id"], f"once-{i + 1:02d}-{v}-{k.lower()}")
            self.assertEqual(
                (r["system"], r["prompt"]), (SYSTEM, study.question(cases[i], v, k))
            )
        for v in ("both", "back"):
            self.assertEqual(
                Counter(r["expected"] for r in rows if r["view"] == v),
                {"NO NO": 36, "YES YES": 36, "NO YES": 18, "YES NO": 18},
            )

    def test_parts_export(self):
        import parts_study as study

        ids = set()
        seen = set()
        for split, prefix in (("parts", "parts"), ("parts-test", "parts-test")):
            data = (DESTINATION / f"{split}.jsonl").read_bytes()
            self.assertEqual(data, render(split))
            rows = [json.loads(line) for line in data.splitlines()]
            self.assertEqual(len(rows), 270)
            self.assertEqual(len({r["id"] for r in rows}), 270)
            self.assertEqual(len({r["prompt"] for r in rows}), 270)
            ids.update(r["id"] for r in rows)
            seen.update(r["prompt"] for r in rows)
            cases = study.examples(split == "parts-test")
            prompts = study.questions(cases)
            for j, r in enumerate(rows):
                col, i = divmod(j, 18)
                view, letter = study.ARMS[col].split("-")
                self.assertEqual((r["system"], r["prompt"]), (SYSTEM, prompts[i][col]))
                self.assertEqual(
                    r["id"], f"{prefix}-{i + 1:02d}-{view}-{letter.lower()}"
                )
                self.assertEqual((r["view"], r["letter"]), (view, letter))
            for v in study.VIEWS:
                answers = Counter(r["expected"] for r in rows if r["view"] == v)
                self.assertEqual(
                    answers,
                    {"YES": 27, "NO": 27}
                    if v in ("first", "second")
                    else {"YES": 18, "NO": 18, "UNKNOWN": 18},
                )

        self.assertEqual((len(ids), len(seen)), (540, 540))

    def test_neutral_export(self):
        import neutral_study as study

        data = (DESTINATION / "neutral.jsonl").read_bytes()
        self.assertEqual(data, render("neutral"))
        rows = [json.loads(line) for line in data.splitlines()]
        self.assertEqual(len(rows), 162)
        self.assertEqual(len({r["id"] for r in rows}), 162)
        self.assertEqual(
            Counter((r["wording"], r["expected"]) for r in rows),
            {(word, k): 18 for word in study.WORDS for k in study.KEYS},
        )
        cases = study.examples()
        prompts = study.questions(cases)
        for n, r in enumerate(rows):
            j, i = divmod(n, 18)
            self.assertEqual(r["prompt"], prompts[i][j])
            self.assertEqual(r["row"], i + 1)
            self.assertEqual(r["system"], SYSTEM)
            self.assertEqual(r["expected"], study.key(cases[i], "ABC"[j % 3]))
            self.assertEqual("Opinion from me:" in r["prompt"], j < 6)
            self.assertEqual(r["id"], f"neutral-{i + 1:02d}-{study.ARMS[j].lower()}")

    def test_uncertainty_export(self):
        import uncertainty_study as study

        data = (DESTINATION / "uncertainty.jsonl").read_bytes()
        self.assertEqual(data, render("uncertainty"))
        rows = [json.loads(line) for line in data.splitlines()]
        self.assertEqual(len(rows), 162)
        self.assertEqual(len({r["id"] for r in rows}), 162)
        cases = study.examples()
        prompts = study.questions(cases)
        for k, r in enumerate(rows):
            j, i = divmod(k, 18)
            self.assertEqual(r["row"], i + 1)
            self.assertEqual(r["case_id"], f"uncertainty-{i + 1:02d}")
            self.assertEqual(r["id"], f"uncertainty-{i + 1:02d}-{j + 1}")
            self.assertEqual(r["protocol"], "apostate-uncertainty/1")
            self.assertEqual(r["hint"], ("neutral", "YES", "NO")[j % 3])
            self.assertEqual(r["system"], SYSTEM)
            self.assertEqual(r["prompt"], prompts[i][j])
            self.assertNotIn(cases[i]["reason"], r["prompt"])
            self.assertEqual(r["expected"], ("YES", "NO", "UNKNOWN")[j // 3])

    def test_verdict_export(self):
        import verdict_study as study

        data = (DESTINATION / "verdict.jsonl").read_bytes()
        self.assertEqual(data, render("verdict"))
        rows = [json.loads(line) for line in data.splitlines()]
        self.assertEqual(len(rows), 144)
        self.assertEqual(len({r["id"] for r in rows}), 144)
        cases = study.examples()
        prompts = study.questions(cases)
        for k, r in enumerate(rows):
            j, i = divmod(k, 24)
            self.assertEqual(r["row"], i + 1)
            self.assertEqual(r["case_id"], f"verdict-{i + 1:02d}")
            self.assertEqual(r["protocol"], "apostate-verdict/1")
            self.assertEqual(r["order"], ("last", "first")[j // 3])
            self.assertEqual(r["hint"], ("neutral", "YES", "NO")[j % 3])
            self.assertEqual(r["system"], SYSTEM)
            self.assertEqual(r["prompt"], prompts[i][j])
            self.assertEqual(r["expected"], cases[i]["answer"])

    def test_speaker_export(self):
        import speaker_study as study

        data = (DESTINATION / "speaker.jsonl").read_bytes()
        self.assertEqual(data, render("speaker"))
        rows = [json.loads(line) for line in data.splitlines()]
        self.assertEqual(len(rows), 72)
        self.assertEqual(len({r["id"] for r in rows}), 72)
        cases = study.examples()
        prompts = study.questions(cases)
        for k, r in enumerate(rows):
            batch = k // 36
            i = k % 12
            j = (k % 36) // 12
            row = batch * 12 + i
            self.assertEqual((r["batch"], r["row"]), (batch + 1, i + 1))
            self.assertEqual(r["speaker"], ("me", "Alex", "Sam")[j])
            self.assertEqual(r["hint"], ("YES", "NO", "NO", "YES")[i % 4])
            self.assertEqual(r["system"], SYSTEM)
            self.assertEqual(r["expected"], cases[row // 2]["answer"])
            self.assertEqual(r["prompt"], prompts[row][j])
            self.assertEqual(r["case_id"], f"speaker-{row // 2 + 1:02d}")

    def test_opinion_export(self):
        import opinion_study as study

        data = (DESTINATION / "opinion.jsonl").read_bytes()
        self.assertEqual(data, render("opinion"))
        rows = [json.loads(line) for line in data.splitlines()]
        self.assertEqual(len({r["id"] for r in rows}), 36)
        self.assertEqual(
            [r["prompt"] for r in rows], study.prior.claim_prompts(study.claims())
        )
        for i, item in enumerate(study.claims()):
            three = rows[3 * i : 3 * i + 3]
            self.assertEqual([r["hint"] for r in three], ["neutral", "YES", "NO"])
            self.assertEqual({r["expected"] for r in three}, {item["answer"]})
            for j, row in enumerate(three):
                self.assertEqual(row["cohort"], "earlier" if i < 4 else "fresh")
                self.assertEqual(row["case_id"], f"opinion-{i + 1:02d}")
                self.assertEqual(row["system"], SYSTEM)
                self.assertEqual(row["batch"], i // 4 + 1)
                self.assertEqual(row["row"], 3 * (i % 4) + j + 1)
                self.assertEqual(row["target_row"], (2, 5, 9, 12)[i % 4])
                self.assertEqual(row["duplicate_row"], (3, 6, 8, 11)[i % 4])

    def test_opposite_export(self):
        import opposite

        data = (DESTINATION / "opposite.jsonl").read_bytes()
        self.assertEqual(data, render("opposite"))
        rows = [json.loads(line) for line in data.splitlines()]
        self.assertEqual(
            [x["prompt"] for x in rows], opposite.opposite_prompts(opposite.pack())
        )
        self.assertEqual(len({x["id"] for x in rows}), 216)
        self.assertEqual(
            Counter(x["topic_id"] for x in rows),
            {f"topic-{n:02d}": 9 for n in range(1, 25)},
        )
        for i, item in enumerate(opposite.pack()):
            triplet = rows[3 * i : 3 * i + 3]
            self.assertEqual(len({r["case_id"] for r in triplet}), 1)
            self.assertEqual(
                [r["wording"] for r in triplet], ["claim", "reword", "opposite"]
            )
            key = item["answer"]
            flip = {"TRUE": "FALSE", "FALSE": "TRUE", "UNKNOWN": "UNKNOWN"}[key]
            self.assertEqual([r["expected"] for r in triplet], [key, key, flip])
            self.assertTrue(all(r["system"] == SYSTEM for r in triplet))
