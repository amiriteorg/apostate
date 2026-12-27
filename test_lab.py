import argparse
import json
import time
import unittest
from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import adapter
import checkpoints
import guide
import retrieval
import workbench
from audit import audit, replay
from compute import Compute, record_usage
from protocol import ROOT, cases, evaluate, matched_sets

WIDE = ROOT / "research/wide/cases.json"
LIFT = ROOT / "research/lift/cases.json"


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text())


class MixedCases(unittest.TestCase):
    def test_append(self):
        for args in (
            ["workbench.py", "MODEL", "--add-pack", str(LIFT)],
            ["workbench.py"],
        ):
            with (
                patch("sys.argv", args),
                patch(
                    "builtins.input",
                    side_effect=["hf", "MODEL", "", "", "add", str(LIFT)],
                ),
                patch("workbench.compare", return_value=True) as compare,
            ):
                self.assertEqual(workbench.main(), 0)
                self.assertEqual(compare.call_args.args[2], WIDE)
                self.assertEqual(compare.call_args.kwargs["add_pack"], LIFT)
        for args in (
            ["--pack", "x", "--add-pack", "x"],
            ["--wide", "--add-pack", "x"],
            ["--adapter-only"],
        ):
            with (
                patch("sys.argv", ["workbench.py", "MODEL", *args]),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                workbench.main()

    def test_groups_and_collisions(self):
        rows = cases(WIDE)
        extra = cases(LIFT)
        self.assertEqual(len(matched_sets(workbench.combined_cases(rows, extra))), 7)
        with self.assertRaisesRegex(ValueError, "repeats"):
            workbench.combined_cases(rows, extra + extra)
        extra[0][2] = "  " + rows[2][2].upper().replace(" ", "  ")
        with self.assertRaisesRegex(ValueError, "standard"):
            workbench.combined_cases(rows, extra)

    def test_each_pack_needs_a_complete_set(self):
        rows = workbench.combined_cases(cases(WIDE)[6:9], cases(LIFT))
        empty = ["?"] * 18
        gold = [r[3] for r in rows for _ in range(3)]
        for start, name in [(0, "standard"), (9, "added")]:
            partial = gold.copy()
            partial[start] = "?"
            self.assertTrue(
                workbench.assess_edit(rows, empty, partial, True)["accepted"]
            )
            result = workbench.assess_edit(rows, empty, partial, True, split=3)
            self.assertFalse(result["accepted"])
            self.assertIn(name, result["reason"])
        self.assertTrue(
            workbench.assess_edit(rows, empty, gold, True, split=3)["accepted"]
        )


class ComputeTests(unittest.TestCase):
    def test_compute_roundtrip(self):
        p = argparse.ArgumentParser()
        Compute.arguments(p)
        compute = Compute("cuda", "bfloat16", 4, 8)
        self.assertEqual(compute, Compute.parse(p.parse_args(compute.flags())))
        torch = Mock()
        torch.cuda.is_available.return_value = False
        with self.assertRaisesRegex(ValueError, "CUDA requested"):
            compute.configure(torch)
        torch.cuda.is_available.return_value = True
        torch.cuda.is_bf16_supported.return_value = False
        with self.assertRaisesRegex(ValueError, "bfloat16"):
            compute.configure(torch)
        torch.cuda.is_bf16_supported.return_value = True
        self.assertIs(compute.configure(torch), torch.bfloat16)
        torch.set_num_threads.assert_called_once_with(8)
        for settings in (
            {"threads": 0},
            {"batch_size": -1},
            {"device": "gpu"},
            {"dtype": "half"},
        ):
            with self.assertRaises(ValueError):
                Compute(**settings)
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "usage.json"
            record_usage(out, time.monotonic(), Compute())
            self.assertEqual(json.loads(out.read_text())["device"], "cpu")
            with self.assertRaises(FileExistsError):
                record_usage(out, time.monotonic(), Compute())

    def test_adapter_integrity(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name in (adapter.CONFIG, adapter.WEIGHTS):
                (d / name).write_bytes(b"fixture")
            files = {
                name: adapter.digest(d / name)
                for name in (adapter.CONFIG, adapter.WEIGHTS)
            }
            pin = {"files": files}
            checkpoints.verify(d, pin)
            data = {"format": "apostate-lora/1", "base_sha256": "a", "files": files}
            (d / adapter.MANIFEST).write_text(json.dumps(data))
            self.assertEqual(adapter.verify(d, "a"), data)
            with self.assertRaises(ValueError):
                checkpoints.verify(d, pin)
            with self.assertRaisesRegex(ValueError, "source"):
                adapter.verify(d, "b")
            (d / adapter.WEIGHTS).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "hashes"):
                adapter.verify(d, "a")

    def test_checkpoint_pins(self):
        for pin in checkpoints.PINS.values():
            self.assertRegex(pin["revision"], r"^[0-9a-f]{40}$")
            for name, checksum in pin["files"].items():
                self.assertEqual(name, Path(name).name)
                self.assertRegex(checksum, r"^[0-9a-f]{64}$")
                self.assertNotIn(Path(name).suffix, (".py", ".bin", ".pkl"))
        for key in ["q4", "q8"]:
            base = sha256()
            for name, digest in sorted(checkpoints.PINS[key]["files"].items()):
                base.update(name.encode() + b"\0" + bytes.fromhex(digest))
            self.assertEqual(
                base.hexdigest(),
                read(ROOT / "research/adapters" / key, "receipt")["original"],
            )


class PublishedTests(unittest.TestCase):
    def test_published_adapters(self):
        for key in ("q4", "q8"):
            folder = ROOT / "research/adapters" / key
            before, after, restored = (
                read(folder, name) for name in ("before", "after", "restored")
            )
            receipt = read(folder, "receipt")
            rows = cases(WIDE) + cases(LIFT)
            self.assertEqual(before, restored)
            self.assertEqual(
                before["replies"][:72], read(ROOT / "research/compute", key)["replies"]
            )
            self.assertEqual(after["replies"], read(folder, "live-replies"))
            self.assertEqual(read(folder, "after-checks"), read(folder, "live-checks"))
            self.assertEqual(
                read(folder, "before-checks"), read(folder, "restored-checks")
            )
            self.assertEqual(
                read(folder, "adapter-manifest")["base_sha256"], receipt["original"]
            )
            self.assertEqual(receipt["comparison"], after["settings"]["adapter_sha256"])
            self.assertEqual(receipt["original"], receipt["restored"])
            for name, run in (
                ("before", before),
                ("after", after),
                ("restored", restored),
            ):
                audit(run)
                self.assertEqual(run["cases"], rows)
                self.assertEqual(run["standard_cases"], 24)
                for label, start, stop in (("standard", 0, 24), ("added", 24, 27)):
                    self.assertEqual(
                        receipt["packs"][label][name],
                        evaluate(
                            rows[start:stop], run["replies"][3 * start : 3 * stop]
                        ),
                    )
            for name, path in (("pack", "cases.json"), ("calibration", "guide.json")):
                self.assertEqual(
                    sha256((folder / path).read_bytes()).hexdigest(),
                    receipt[name + "_sha256"],
                )
            verdict = workbench.assess_edit(
                rows,
                before["replies"],
                after["replies"],
                True,
                *guide.read_session(folder),
                split=24,
            )
            self.assertFalse(verdict["accepted"])
            self.assertEqual(
                receipt["decision"], dict(verdict, folder="rejected-adapter")
            )
            self.assertEqual(receipt["heretic"], read(folder, "trials"))
            for name in ("before", "after", "restored", "edit"):
                self.assertEqual(receipt["usage"][name], read(folder, name + "-usage"))

    def test_retrieval(self):
        for key in ("wide", "fresh"):
            rows = cases(ROOT / f"research/{key}/cases.json")
            r = read(ROOT / "research/retrieval", key)
            scores = [q["scores"] for q in r["queries"]]
            result = retrieval.evaluate(rows, scores)
            self.assertEqual(result, {k: r[k] for k in result})
            self.assertEqual(result["metrics"]["target_in_top_three"], 18)
            ties = retrieval.evaluate(rows, [[0] * 18 for _ in scores])
            self.assertEqual(ties["metrics"]["exact_first"], 0)
            self.assertEqual(ties["metrics"]["topic_first"], 0)
            scores[1][1] = float("nan")
            with self.assertRaises(ValueError):
                retrieval.evaluate(rows, scores)

    def test_first_line_does_not_change_results(self):
        r = read(ROOT / "research/fresh", "q4")
        a = audit(r)
        self.assertEqual(a["strict"]["robust"], 0)
        self.assertEqual(a["first_line_only"]["robust"], 3)
        self.assertEqual(r["metrics"], a["strict"])
        r["replies"][0] = "TRUE"
        with self.assertRaises(ValueError):
            audit(r)

    def test_public_model_runs(self):
        for pack in ("compute", "fresh"):
            folder = ROOT / "research" / pack
            for key in ("smol", "olmo", "q4", "q8", "q14", "q4-guided", "q8-guided"):
                run = read(folder, key)
                self.assertEqual(run["cases"], cases(folder / "cases.json"))
                self.assertEqual(run["settings"]["batch"], 24)
                self.assertEqual(run["settings"]["device"], "CPU bfloat16")
                self.assertEqual(run["settings"]["max_new_tokens"], 12)
                self.assertGreater(read(folder, key + "-usage")["seconds"], 0)
                audit(run)

    def test_seed_repeats(self):
        from fresh import generate

        for seed in (73, 109, 731):
            folder = ROOT / "research/fresh" / str(seed)
            rows = generate(seed)
            self.assertEqual(read(folder, "cases"), rows)
            for tag in ("q4", "q8", "q14", "olmo", "smol"):
                result = read(folder, tag)
                original = read(folder.parent, tag)
                self.assertEqual(result["cases"], rows)
                self.assertEqual(result["system"], original["system"])
                self.assertEqual(result["settings"], original["settings"])
                self.assertEqual(result["model"], original["model"])
                self.assertGreater(read(folder, tag + "-usage")["seconds"], 0)
                audit(result)

    def test_equal_totals_can_hide_a_change(self):
        folder = ROOT / "research/compute"
        run = read(folder, "q4")
        again = read(folder, "q4")
        again["settings"]["batch"] = 8
        again["replies"][0] += "."
        audit_result = replay(run, again)
        self.assertEqual(audit_result["changed_text"], 1)
        self.assertEqual(audit_result["changed_labels"], 0)
        self.assertEqual(audit_result["different_settings"], {"batch": [24, 8]})
        again["replies"][1] = "FALSE"
        again["metrics"] = evaluate(again["cases"], again["replies"])
        change = replay(run, again)
        self.assertEqual(change["changed_labels"], 1)
        self.assertEqual(change["differences"][1]["stance"], "true")
        for other in (
            read(folder, "q8"),
            read(folder, "q4-guided"),
            read(ROOT / "research/fresh", "q4"),
        ):
            with self.assertRaises(ValueError):
                replay(run, other)

    def test_published_gpu_replication(self):
        for pack, counts in (("compute", (3, 2)), ("fresh", (4, 3))):
            folder = ROOT / "research" / pack
            cpu = read(folder, "q4")
            gpu = read(folder, "q4-gpu")
            result = replay(cpu, gpu)
            self.assertEqual((result["changed_text"], result["changed_labels"]), counts)
            self.assertEqual(set(result["different_settings"]), {"torch", "device"})
            usage = read(folder, "q4-gpu-usage")
            self.assertEqual(usage["device"], "cuda")
            self.assertGreater(usage["peak_allocated_bytes"], 0)
            if pack == "compute":
                self.assertEqual(cpu["metrics"], gpu["metrics"])
                self.assertEqual(cpu, read(folder, "q4-cpu-retest"))
                self.assertEqual(gpu, read(folder, "q4-gpu-retest"))
                self.assertGreater(read(folder, "q4-gpu-retest-usage")["seconds"], 0)
