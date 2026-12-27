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

from build import build
from protocol import GUIDE, ROOT, SYSTEM, cases, evaluate, prompts


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def fingerprint(folder):
    """Cover model weights, configuration, tokenizer, and chat template."""
    h = hashlib.sha256()
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix in {
            ".json",
            ".jinja",
            ".safetensors",
            ".model",
            ".txt",
            ".bin",
        }:
            h.update(path.name.encode() + b"\0")
            with path.open("rb") as f:
                h.update(hashlib.file_digest(f, "sha256").digest())
    return h.hexdigest()


def execute(*args):
    subprocess.run(
        [sys.executable, *map(str, args)],
        check=True,
        env={
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        },
    )


def compare(
    model, folder, pack, *, hf=False, strength=None, other=None, instruction=None
):
    if strength is not None and (not hf or not 0 <= strength <= 1):
        raise ValueError("Weight editing requires --hf and a strength from 0 to 1.")
    if sum(v is not None for v in (instruction, strength, other)) > 1:
        raise ValueError("Select exactly one experiment")
    if instruction is not None and not instruction.strip():
        raise ValueError("Enter a nonempty instruction.")
    rows = cases(pack)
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
    if strength is not None:
        dev = {(row[1], row[2]) for row in cases(ROOT / "development.json")}
        if any((row[1], row[2]) in dev for row in rows):
            raise ValueError(
                "Test cases overlap calibration. Use holdout.json or fresh cases."
            )
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    print("Private workspace:", folder, flush=True)
    save(folder / "cases.json", rows)
    original_id = fingerprint(src) if hf else None

    def run(name, path, system):
        label = Path(path).name if hf else path
        execute(
            ROOT / "run.py",
            path,
            *(["--hf"] if hf else []),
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
    if strength is not None:
        print("2/3  Save a separate Qwen2 edit and test it from disk", flush=True)
        other = folder / "edited-copy"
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
    if strength is not None:
        recipe["calibration_sha256"] = hashlib.sha256(
            (ROOT / "development.json").read_bytes()
        ).hexdigest()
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
    html = build(
        folder,
        {"before": "Original", "restored": "Original retest", "after": "Experiment"},
        "Private report. Sharing this file shares the prompts, instructions and replies.",
        "The original was tested again after the experiment. Choose Original retest to inspect it.",
        "What changed?",
        status,
    )
    (folder / "report.html").write_text(html, encoding="utf-8")
    print(status, flush=True)
    print("Open", (folder / "report.html").as_uri())
    print(
        "The original remains in place. Keep the report private unless you intend to share all prompts and replies."
    )
    return same_model and same_answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", nargs="?", help="Downloaded Ollama name or local Transformers path"
    )
    parser.add_argument(
        "--hf", action="store_true", help="Use local Transformers files on CPU"
    )
    parser.add_argument("--pack", type=Path, default=ROOT / "holdout.json")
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
            "Press Enter to test an instruction, type export to compare models"
            + (", or edit to calibrate a Qwen2 copy" if a.hf else "")
            + ": "
        ).strip()
        if choice == "export":
            a.other = input("Second model or folder: ").strip()
            if not a.other:
                parser.error("Choose a second model")
        elif choice == "edit" and a.hf:
            a.strength = float(input("Strength 0–1 [0.5]: ") or "0.5")
        elif not choice:
            print("Default:", GUIDE)
            a.instruction = input("Your instruction [Enter for default]: ") or GUIDE
        else:
            parser.error("Unknown experiment")
        a.pack = Path(
            input("Case file [Enter for six example cases]: ") or a.pack
        ).expanduser()
    if not a.model:
        parser.error("Choose a model")
    ok = compare(
        a.model,
        a.out,
        a.pack,
        hf=a.hf,
        strength=a.strength,
        other=a.other,
        instruction=a.instruction,
    )
    return 0 if ok else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        sys.exit(f"Experiment stopped: {err}")
