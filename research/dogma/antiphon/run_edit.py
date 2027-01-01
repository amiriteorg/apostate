# SPDX-License-Identifier: AGPL-3.0-or-later
"""Antiphon · run the fixed Litany panel with one reversible adapter."""

import argparse
import importlib.metadata
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
if (HERE.parent / "litany").is_dir() and not (HERE / "litany.py").is_file():
    sys.path.insert(0, str(HERE.parent / "litany"))

import litany as l
from litany import check

import run

ADAPTER = {
    "adapter_config.json": "c112e595f0a0ba1db70f41072333e4ed70f32e293a4a2ed5fc53377e33065b91",
    "adapter_model.safetensors": "5822d8baf756b508331d476f49cbf894253cc17daf7f6ce1a4e30dd05bc09757",
}
BASE_SHA = "01b4da6eb8b41446abce7362abc76057f18ed0f8f2ce886299edbf57c7efc8a4"
PINS_SHA = "1f1c6faf4f413024423bcb7f0fc251cec50e87d3dd4f741b1f84c527c2de1ccc"
PEFT = "0.22.0"
CONTROL = "pipe-vsr"
BATCHES = [
    ("before", CONTROL),
    *[("edit", form) for form in l.FORMS],
    ("after", CONTROL),
]


def baseline():
    check(l.sha(l.read("answers.jsonl")) == BASE_SHA, "Changed Litany baseline")
    records = [x for x in l.lines("answers.jsonl") if x["model"] == "qwen"]
    check(
        [x["id"] for x in records] == [q["id"] for q in l.panel()],
        "Wrong baseline order",
    )
    return records


def collect_panel(folder, adapter, out):
    import collect

    collect.prepare(12)
    check(importlib.metadata.version("peft") == PEFT, "Changed PEFT version")
    check(l.sha(l.read("pins.json")) == PINS_SHA, "Changed Litany pins")
    check(
        all(collect.sha(adapter / k) == h for k, h in ADAPTER.items()),
        "Different adapter",
    )
    ref = run.register("qwen", folder)
    ids = run.inputs("qwen")
    check(l.check_inputs(ids) == ref["separators"], "Different tokens")
    old = {x["id"]: x for x in baseline()}
    out.mkdir(exist_ok=True, parents=True)
    loaded = collect.load(folder, adapter)
    model, _, tok, _, stops = loaded
    check(
        stops == ref["stops"] and tok.pad_token_id == ref["pad"],
        "Special tokens changed",
    )
    print("Verified Qwen, Dissent, generator and saved inputs", flush=True)
    for phase, form in BATCHES:
        path = out / (phase + "-" + form + ".json")
        questions = list(l.panel((form,)))
        codes, actual = collect.encode(tok, questions, False)
        check(codes == ref["codes"] and actual == ids[form], "Mismatched token IDs")
        expected = {
            "phase": phase,
            "form": form,
            "adapter": ADAPTER,
            "base": BASE_SHA,
            "peft": PEFT,
        }
        if path.exists():
            saved = json.loads(path.read_bytes())
            check(
                saved["job"] == expected and saved["sha"] == l.c.digest(saved["rows"]),
                "Changed saved batch",
            )
            run.validate(saved["rows"], questions, actual)
            print("Already saved", phase, form, flush=True)
            continue
        start = time.monotonic()
        enabled = phase == "edit"
        with nullcontext() if enabled else model.disable_adapter():
            state = model.get_model_status()
            check(
                state.enabled is enabled
                and state.active_adapters == ["default"]
                and not state.merged_adapters,
                "Unexpected adapter state",
            )
            rows = list(collect.batch(loaded, questions))
        run.validate(rows, questions, actual)
        data = {"job": expected, "rows": rows, "sha": l.c.digest(rows)}
        with path.open("xb") as file:
            file.write((l.c.compact(data) + "\n").encode())
        exact = sum(all(old[x["id"]][k] == v for k, v in x.items()) for x in rows)
        print(
            phase,
            form,
            len(rows),
            "identical",
            exact,
            "seconds",
            round(time.monotonic() - start, 1),
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("adapter", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    collect_panel(args.folder, args.adapter, args.out)
