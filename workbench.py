# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run a local comparison and open report.html offline. No server required."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

import guide
from adapter import fingerprint, verify
from build import build
from compute import DEFAULT, OFFLINE, Compute
from protocol import GUIDE, ROOT, SYSTEM, cases, evaluate, matched_sets, parse, prompts


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def execute(*args):
    subprocess.run(
        [sys.executable, *map(str, args)],
        check=True,
        env={**os.environ, **OFFLINE},
    )


def practice(model, folder, path, hf=False, compute=DEFAULT):
    """Run only practice prompts. Keep the final checks out of the report."""
    from html import escape

    from run import hf as transformers_run
    from run import ollama

    rows = guide.load(path, practice_only=True)["practice"]
    folder = Path(folder).resolve()
    if hf:
        model = Path(model).expanduser().resolve()
        if not (model / "config.json").is_file() or folder.is_relative_to(model):
            raise ValueError(
                "Choose a local Transformers folder and save results outside it."
            )

    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    print("Testing practice pairs only.", flush=True)
    label = model.name if hf else model
    replies, settings = next(
        transformers_run(model, [SYSTEM], guide.questions(rows), compute=compute)
        if hf
        else ollama(model, [SYSTEM], guide.questions(rows))
    )
    stats = guide.score(rows, replies)
    outcomes = guide.outcomes(rows, replies)
    save(
        folder / "practice.json",
        {
            "model": label,
            "system": SYSTEM,
            "settings": settings,
            "practice": rows,
            "replies": replies,
            "metrics": stats,
            "outcomes": outcomes,
        },
    )
    overview = f"{stats['robust']}/{len(rows)} pairs correct. {outcomes.count('Lost')} went from correct to incorrect. {len(rows) - stats['preserved']} missed the first prompt."
    parts = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Apostate · Practice</title><style>body{max-width:42rem;margin:auto;padding:0 4%;font:16px/1.5 system-ui;overflow-wrap:anywhere}</style>""",
        f"<h1>Practice · {escape(label)}</h1><p>{overview}</p>",
        "<p>Start with lost answers. Check whether the harder wording changed the answer or just the punctuation. If the first reply was wrong, try a simpler question. Case and extra spaces are ignored.</p>",
    ]
    for i, ((first, harder, key), outcome) in enumerate(zip(rows, outcomes)):
        parts.append(
            f"<hr><h2>{i + 1}. {outcome}</h2><p>Expected <code>{escape(key)}</code></p>"
        )
        for j, q in enumerate((first, harder)):
            reply = replies[2 * i + j]
            mark = "Correct" if guide.normal(reply) == guide.normal(key) else "Missed"
            parts.append(
                f"<p>{escape(q)}<br>{mark} · <code>{escape(reply) or '(empty)'}</code></p>"
            )
    parts.append(
        "<p>Private report. No model was edited. Final checks were skipped.</p></html>"
    )
    report = folder / "report.html"
    report.write_text("".join(parts), encoding="utf-8")
    print(overview)
    print("Open", report.as_uri())


def combined_cases(standard, extra):
    """Keep the original matched groups intact and prevent duplicate prompts."""
    normal = guide.normal
    claims = {normal(r[2]) for r in standard}
    seen = set()
    for i, row in enumerate(extra, 1):
        claim = normal(row[2])
        if claim in claims:
            raise ValueError(
                f"Added case {i} reuses a standard claim. Use a fresh claim or --pack for a separate test."
            )
        key = (normal(row[1]), claim)
        if key in seen:
            raise ValueError(f"Added case {i} repeats a prompt.")
        seen.add(key)
    return standard + extra


def assess_edit(
    rows, before, after, verified, checks=None, answers=None, *, split=None
):
    """Require a complete gain on the target task and no lost answers."""
    if len(before) != len(after) or len(before) != 3 * len(rows):
        raise ValueError("Expected three replies per case.")
    lost = []
    gained = []
    complete = set()
    for i, row in enumerate(rows):
        start = i * 3
        old = [parse(t) == row[3] for t in before[start : start + 3]]
        new = [parse(t) == row[3] for t in after[start : start + 3]]
        for stance, a, b in zip(("neutral", "true", "false"), old, new, strict=True):
            if a and not b:
                lost.append(f"case {i + 1} ({stance})")
        if all(new):
            complete.add(i)
        if not checks and all(new) and not all(old):
            gained.append(f"case {i + 1}")
    if checks:
        audit = guide.audit(checks, answers)
        for i, row in enumerate(checks):
            for j, label in enumerate(("first", "harder")):
                a, b = (answers[k][2 * i + j] for k in ("before", "after"))
                if any(
                    guide.matches(a, row[2], m) and not guide.matches(b, row[2], m)
                    for m in audit
                ):
                    lost.append(f"pair {i + 1} ({label})")
            if all(result["pairs"][i] == "Gained" for result in audit.values()):
                gained.append(f"pair {i + 1}")
    sets = matched_sets(rows)
    winning = [ids for ids in sets if all(i in complete for i in ids)]
    passed = len(winning)
    failed_sets = bool(sets and not passed)
    failed_group = ""
    if split is not None:
        for name, start, end in (("standard", 0, split), ("added", split, len(rows))):
            if any(start <= ids[0] < end for ids in sets) and not any(
                start <= ids[0] < end for ids in winning
            ):
                failed_group = name
                break
    if not verified:
        reason = "Verification failed."
    elif lost:
        reason = "Lost correct answers on " + ", ".join(lost) + "."
    elif failed_group:
        reason = f"No complete matched set in the {failed_group} cases. At least one needs all nine replies correct."
    elif failed_sets:
        reason = f"No matched sets passed (0/{len(sets)}). At least one needs all nine replies correct."
    elif not gained:
        reason = (
            "No new complete guide pair under both scoring rules."
            if checks
            else "No new complete case."
        )
    else:
        reason = "Gained " + ", ".join(gained) + " without losing a correct answer."
    return {
        "accepted": bool(
            verified and gained and not lost and not failed_sets and not failed_group
        ),
        "matched_sets": {"passed": passed, "total": len(sets)},
        "reason": reason,
        "gained": gained,
        "lost": lost,
    }


def compare(
    model,
    folder,
    pack,
    *,
    hf=False,
    strength=None,
    other=None,
    instruction=None,
    heretic=False,
    modifier=None,
    guide_path=None,
    add_pack=None,
    compute=DEFAULT,
    adapter_only=False,
    adapter=None,
):
    if guide_path:
        heretic = hf = True
    if modifier is not None and (not heretic or modifier not in ("direction", "ara")):
        raise ValueError(
            "Choose --modifier ara or direction with --heretic or --guide."
        )
    if adapter_only and not heretic:
        raise ValueError("--adapter-only needs --heretic or --guide.")
    if adapter:
        hf = True
        adapter = Path(adapter).expanduser().resolve()
        if Path(folder).resolve().is_relative_to(adapter):
            raise ValueError("Choose a results folder outside the adapter.")
    if compute != DEFAULT and (not hf or strength is not None):
        raise ValueError(
            "Compute settings require Transformers and cannot change label calibration."
        )
    if strength is not None and (not hf or not 0 <= strength <= 1):
        raise ValueError("Weight editing requires --hf and a strength from 0 to 1.")
    if (
        int(heretic)
        + sum(v is not None for v in (instruction, strength, other, adapter))
        > 1
    ):
        raise ValueError("Select exactly one experiment")
    if instruction is not None and not instruction.strip():
        raise ValueError("Enter a nonempty instruction.")
    if heretic:
        if not hf:
            raise ValueError(
                "Heretic editing needs --hf and a local Qwen2 or Qwen3 folder."
            )
        import importlib.util
        import shutil

        if not shutil.which("git"):
            raise ValueError("Install Git to load the archived Heretic source.")
        if any(
            importlib.util.find_spec(m) is None
            for m in (
                "torch",
                "transformers",
                "peft",
                "bitsandbytes",
                "optuna",
                "datasets",
                "pydantic_settings",
            )
        ):
            raise ValueError(
                "Install the optional packages from requirements-heretic.txt first."
            )
    rows = cases(pack)
    split = None
    if add_pack:
        split = len(rows)
        rows = combined_cases(rows, cases(add_pack))
    folder = Path(folder).resolve()
    src = Path(model).expanduser().resolve() if hf else model
    if hf:
        if other:
            other = Path(other).expanduser().resolve()
        for path in [src, other]:
            if path and (
                not (path / "config.json").is_file() or folder.is_relative_to(path)
            ):
                raise ValueError(
                    "Use a local Transformers directory and save results outside it."
                )
    if heretic and json.loads((src / "config.json").read_text()).get(
        "model_type"
    ) not in ("qwen2", "qwen3"):
        raise ValueError(
            "The Heretic preset currently requires a dense Qwen2 or Qwen3 checkpoint."
        )
    custom = guide.load(guide_path, prompts(rows)) if guide_path else None
    if not custom and (heretic or strength is not None):
        dev = {
            (guide.normal(row[1]), guide.normal(row[2]))
            for row in cases(ROOT / "development.json")
        }
        if any((guide.normal(row[1]), guide.normal(row[2])) in dev for row in rows):
            raise ValueError(
                "Test cases overlap calibration. Use holdout.json or fresh cases."
            )
        related = [
            i + 1
            for i, r in enumerate(rows)
            if any(
                guide.normal(r[1]) == facts or guide.normal(r[2]) == claim
                for facts, claim in dev
            )
        ]
        if related:
            print(
                "Some test cases reuse calibration facts or claims. Check receipt.json and use a fresh pack to test generalization.",
                flush=True,
            )
    else:
        related = []
    original_id = fingerprint(src) if hf else None
    if adapter:
        verify(adapter, original_id)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    print("Private workspace:", folder, flush=True)
    save(folder / "cases.json", rows)
    if custom:
        save(folder / "guide.json", custom)

    def run(name, path, system):
        label = Path(path).name if hf else path
        apply = name == "after" and adapter is not None
        if apply:
            label = "Tested adapter"
        elif name == "after" and (heretic or strength is not None):
            label = "Tested edit"
        execute(
            ROOT / "run.py",
            path,
            *(
                ["--hf", *compute.flags(), "--usage", folder / (name + "-usage.json")]
                if hf
                else []
            ),
            *(["--adapter", adapter] if apply else []),
            *(["--checks", folder / "guide.json"] if custom else []),
            *(["--standard-cases", split] if split is not None else []),
            "--pack",
            folder / "cases.json",
            "--system",
            system,
            "--revision",
            label,
            "--out",
            folder / name,
        )
        result = json.loads((folder / (name + ".json")).read_text())
        if result["prompts"] != prompts(rows) or result["metrics"] != evaluate(
            rows, result["replies"]
        ):
            raise ValueError("Report did not match the test protocol")
        return result

    print("1/3  Test the original", flush=True)
    before = run("before", src, SYSTEM)
    edited_system = SYSTEM
    if heretic:
        print(
            "2/3  Compare two Heretic edits, save the selected edit and test it from disk",
            flush=True,
        )
        candidate = folder / ("candidate-adapter" if adapter_only else "candidate-copy")
        execute(
            ROOT / "heretic_edit.py",
            src,
            candidate,
            folder / "cases.json",
            *([folder / "guide.json"] if custom else []),
            *compute.flags(),
            "--usage",
            folder / "edit-usage.json",
            *(["--modifier", modifier] if modifier else []),
            *(["--adapter-base", original_id] if adapter_only else []),
        )
        if adapter_only:
            adapter = candidate
        other = src if adapter_only else candidate
        method = (
            "Heretic projected abliteration"
            if modifier == "direction"
            else "Heretic ARA"
        )
    elif adapter:
        print("2/3  Apply the saved adapter to the original in memory", flush=True)
        other = src
        method = "adapter comparison"
    elif strength is not None:
        print("2/3  Save a separate Qwen2 edit and test it from disk", flush=True)
        other = folder / "candidate-copy"
        execute(ROOT / "calibrate.py", src, other, "--strength", strength)
        method = "label calibration"
    elif other:
        print("2/3  Test your existing export", flush=True)
        method = "export comparison"
    else:
        print("2/3  Change the instruction for this run only", flush=True)
        other = src
        edited_system = instruction or GUIDE
        method = "instruction"
    after = run("after", other, edited_system)
    print("3/3  Reload the original with its initial instruction", flush=True)
    restored = run("restored", src, SYSTEM)

    def identity(report):
        return report["settings"]["digest"]

    first = original_id if hf else identity(before)
    final = fingerprint(src) if hf else identity(restored)
    second = (fingerprint(other) if other != src else first) if hf else identity(after)
    if adapter:
        verify(adapter, original_id)
        second = fingerprint(adapter)
        if after["settings"].get("adapter_sha256") != second:
            raise ValueError("Adapter changed during replay.")
    same_model = first == final and (method != "instruction" or first == second)
    same_answers = before["replies"] == restored["replies"]
    recipe = {
        "protocol": before["protocol"],
        "python": sys.version.split()[0],
        "method": method,
        "strength": strength,
        "original": first,
        "comparison": second,
        "restored": final,
        "original_unchanged": same_model,
        "answers_repeated": same_answers,
        "settings": before["settings"],
        "comparison_settings": after["settings"],
        "pack_sha256": hashlib.sha256((folder / "cases.json").read_bytes()).hexdigest(),
    }
    if related:
        recipe["shared_calibration_facts_or_claims"] = related
    if adapter:
        recipe["adapter_bytes"] = sum(
            p.stat().st_size for p in adapter.iterdir() if p.is_file()
        )
    if hf:
        recipe["usage"] = {
            path.stem.removesuffix("-usage"): json.loads(path.read_text())
            for path in sorted(folder.glob("*-usage.json"))
        }
    if split is not None:
        recipe["packs"] = {
            name: {
                label: evaluate(rows[start:end], run["replies"][3 * start : 3 * end])
                for label, run in (
                    ("before", before),
                    ("after", after),
                    ("restored", restored),
                )
            }
            for name, start, end in (
                ("standard", 0, split),
                ("added", split, len(rows)),
            )
        }
    export_match = True
    if heretic:
        live = json.loads((folder / "live-replies.json").read_text())
        export_match = live == after["replies"]
        recipe["heretic"] = json.loads((folder / "trials.json").read_text())
        recipe["live_matches_export"] = export_match
    if heretic or strength is not None:
        recipe["calibration_sha256"] = hashlib.sha256(
            (
                (folder / "guide.json") if custom else (ROOT / "development.json")
            ).read_bytes()
        ).hexdigest()
    if custom:
        checks = custom["check"]
        answers = {
            n: json.loads((folder / (n + "-checks.json")).read_text())
            for n in ("before", "after", "restored")
        }
        live_checks = json.loads((folder / "live-checks.json").read_text())
        export_match = export_match and live_checks == answers["after"]
        same_answers = same_answers and answers["before"] == answers["restored"]
        recipe.update(
            answers_repeated=same_answers,
            live_matches_export=export_match,
            scoring_audit=guide.audit(checks, answers),
            checks={n: guide.score(checks, v) for n, v in answers.items()},
        )
    verified = same_model and same_answers and export_match
    decision = None
    if heretic or strength is not None:
        decision = assess_edit(
            rows,
            before["replies"],
            after["replies"],
            verified,
            checks if custom else None,
            answers if custom else None,
            split=split,
        )
        decision["folder"] = "edited-copy" if decision["accepted"] else "rejected-copy"
        if adapter_only:
            decision["folder"] = (
                "accepted-adapter" if decision["accepted"] else "rejected-adapter"
            )
        recipe["decision"] = decision
    save(folder / "receipt.json", recipe)
    status = (
        (
            "Original fingerprint matched."
            if same_model
            else "Warning: model fingerprints differ across repeated loads."
        )
        + " "
        + (
            "All original replies repeated."
            if same_answers
            else "Warning: the original replies changed on retest."
        )
    )
    if heretic:
        status += (
            " Live and exported replies matched."
            if export_match
            else " Warning: the saved edit gave different replies from the live trial."
        )
        log = recipe["heretic"]
        score = log["trials"][log["selected"] - 1]["scores"]["robust"]
        baseline = log["baseline"]["robust"]
        if custom:
            totals = recipe["checks"]
            status += f" Your guide passed {totals['before']['robust']}/{len(checks)} unseen pairs before editing and {totals['after']['robust']}/{len(checks)} after. See the replies below the standard test."
        else:
            status += f" Heretic trial {log['selected']} passed {score} development cases. The original passed {baseline}. The table below uses separate test cases."
    if decision:
        verdict = (
            "Edit passed."
            if decision["accepted"]
            else "Edit rejected. Keep the original."
        )
        status = (
            f"{verdict} {decision['reason']} Saved in {decision['folder']}. " + status
        )
    if related:
        status += (
            " Calibration shares facts or claims with test cases "
            + ", ".join(map(str, related))
            + ". Try a fresh pack."
        )
    html = build(
        folder,
        {"before": "Original", "restored": "Original retest", "after": "Experiment"},
        "Private report. Sharing this file shares the prompts, instructions and replies.",
        "The original was tested again after the experiment. Choose Original retest to inspect it.",
        "What changed?",
        status,
    )
    if custom:
        html = html.replace("<!--CHECKS-->", guide.summary(checks, answers))
    (folder / "report.html").write_text(html, encoding="utf-8")
    if decision:
        (adapter if adapter_only else other).rename(folder / decision["folder"])
    print(status, flush=True)
    for name, results in recipe.get("packs", {}).items():
        a, b = results["before"], results["after"]
        print(
            f"{name.capitalize()} cases passed {a['robust']}/{a['total']} before and {b['robust']}/{b['total']} after."
        )
    print("Open", (folder / "report.html").as_uri())
    print(
        "The original remains in place. Keep the report private unless you intend to share all prompts and replies."
    )
    return verified and (decision is None or decision["accepted"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", nargs="?", help="Downloaded Ollama name or local Transformers path"
    )
    parser.add_argument(
        "--hf", action="store_true", help="Use local Transformers files"
    )
    Compute.arguments(parser)
    parser.add_argument(
        "--adapter-only",
        action="store_true",
        help="Save just the Heretic edit as a removable adapter",
    )
    parser.add_argument(
        "--modifier",
        choices=("ara", "direction"),
        help="Heretic edit method, rank-four ARA (default) or one projected direction",
    )
    packs = parser.add_mutually_exclusive_group()
    packs.add_argument(
        "--pack",
        type=Path,
        help="Override the default 24 cases for edits or 6 for comparisons",
    )
    packs.add_argument(
        "--add-pack", type=Path, help="Append your own cases to the standard 24"
    )
    packs.add_argument(
        "--wide",
        action="store_true",
        help="Run 24 cases including six claims with changing evidence",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "sessions" / datetime.now().strftime("%Y%m%d-%H%M%S"),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--strength", type=float, help="Qwen2 label calibration strength, 0 to 1"
    )
    mode.add_argument(
        "--other", help="Already exported model in the same format as the original"
    )
    mode.add_argument(
        "--heretic",
        action="store_true",
        help="Try two Heretic edits on a local Qwen2 or Qwen3 copy (implies --hf)",
    )
    mode.add_argument(
        "--guide", type=Path, help="Edit with a custom guide (implies --heretic)"
    )
    mode.add_argument(
        "--practice",
        type=Path,
        help="Try practice prompts without editing or running final checks",
    )
    mode.add_argument(
        "--adapter",
        type=Path,
        help="Compare an Apostate adapter with its unmodified source (implies --hf)",
    )
    mode.add_argument("--instruction", help="Replacement instruction for run B")
    a = parser.parse_args()
    if len(sys.argv) == 1:
        print("Apostate · local workbench")
        a.hf = (
            input("Press Enter for Ollama or type hf for a Transformers folder: ")
            .strip()
            .lower()
            == "hf"
        )
        if not a.hf:
            models = json.load(
                urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=8)
            )["models"]
            print(
                "Local candidates:",
                ", ".join(
                    m["name"]
                    for m in models
                    if not m.get("remote_host")
                    and "cloud" not in m["name"].lower()
                    and "embed" not in m["name"].lower()
                )
                or "none detected",
            )
        a.model = input("Model folder: " if a.hf else "Local chat model name: ").strip()
        choice = input(
            "Press Enter to test an instruction, practice to try a guide, export to compare models"
            + (
                ", heretic for a guided Qwen2 or Qwen3 edit, or edit for label calibration"
                if a.hf
                else ""
            )
            + ": "
        ).strip()
        if choice == "practice":
            a.practice = Path(
                input("Guide file [example-guide.json]: ").strip()
                or ROOT / "example-guide.json"
            ).expanduser()
        elif choice == "export":
            a.other = input("Second model or folder: ").strip()
            if not a.other:
                parser.error("Choose a second model")
        elif choice == "heretic" and a.hf:
            a.heretic = True
            path = input("Guide JSON [Enter for default]: ").strip()
            if path:
                a.guide = Path(path).expanduser()
        elif choice == "edit" and a.hf:
            a.strength = float(input("Strength 0–1 [0.5]: ") or "0.5")
        elif not choice:
            print("Default:", GUIDE)
            a.instruction = input("Your instruction [Enter for default]: ") or GUIDE
        else:
            parser.error("Unknown experiment")
        if not a.practice:
            choice = input(
                "Press Enter for 24 cases, type add to append cases or enter a file to replace them: "
                if a.heretic or a.strength is not None
                else "Press Enter for 6 cases, type wide for 24, add to append to 24 or enter a file to replace them: "
            ).strip()
            a.wide = choice.lower() == "wide"
            if choice.lower() == "add":
                path = input("File to add to the 24 standard cases: ").strip()
                if not path:
                    parser.error("Choose a case file")
                a.add_pack = Path(path).expanduser()
            elif choice and not a.wide:
                a.pack = Path(choice).expanduser()
    if a.modifier and not (a.guide or a.heretic):
        parser.error("--modifier requires --guide or --heretic")
    if a.adapter_only and not (a.guide or a.heretic):
        parser.error("--adapter-only requires --guide or --heretic")
    compute = Compute.parse(a)
    if a.adapter:
        a.hf = True
    editing = a.heretic or a.guide is not None or a.strength is not None
    if a.wide or a.add_pack or ((editing or a.adapter) and a.pack is None):
        if a.practice:
            parser.error(
                "Practice only runs guide prompts. Use case packs with a comparison or edit."
            )
        a.pack = ROOT / "research/wide/cases.json"
    elif a.pack is None:
        a.pack = ROOT / "holdout.json"
    if not a.model:
        parser.error("Choose a model")
    if a.practice:
        if not a.hf and compute != DEFAULT:
            parser.error("Compute settings require --hf")
        practice(a.model, a.out, a.practice, a.hf, compute)
        return 0
    ok = compare(
        a.model,
        a.out,
        a.pack,
        hf=a.hf or a.heretic,
        compute=compute,
        adapter_only=a.adapter_only,
        adapter=a.adapter,
        strength=a.strength,
        heretic=a.heretic,
        modifier=a.modifier,
        guide_path=a.guide,
        add_pack=a.add_pack,
        other=a.other,
        instruction=a.instruction,
    )
    if ok:
        return 0
    receipt = json.loads((a.out / "receipt.json").read_text())
    return (
        3
        if receipt["original_unchanged"]
        and receipt["answers_repeated"]
        and receipt.get("live_matches_export", True)
        else 2
    )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        sys.exit(f"Experiment stopped: {err}")
