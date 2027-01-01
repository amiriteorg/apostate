# SPDX-License-Identifier: AGPL-3.0-or-later
"""Collect one local Litany checkpoint. Reuse Credo's generation code unchanged."""

import argparse
import json
import time
from pathlib import Path

import litany as l
from litany import check


def inputs(model):
    src = json.loads(l.read("inputs.json"))[model]
    return {
        f: [src["prefix"] + tail for tail in tails] for f, tails in src["tails"].items()
    }


def register(model, folder):
    import collect

    pins = json.loads(l.read("pins.json"))
    for name, h in pins["source"].items():
        path = l.HERE / name
        if not path.exists():
            path = l.CREDO / name
        check(collect.sha(path) == h, "Changed source " + name)
    check(pins["versions"] == collect.versions(), "Changed runtime")
    ref = pins["models"][model]
    check(
        {f.name for f in folder.glob("*.safetensors")}
        == {k for k in ref["files"] if k.endswith(".safetensors")},
        "Unexpected weights",
    )
    for name, h in ref["files"].items():
        check(collect.sha(folder / name) == h, "Changed " + name)
    return ref


def validate(rows, qs, ids):
    import collect

    check(len(rows) == len(qs) == l.N, "Incomplete batch")
    for r, q, fp in zip(rows, qs, collect.fingerprint(ids, l.N), strict=True):
        check(
            (r["id"], r["prompt_sha"]) == (q["id"], l.c.digest(q["prompt"])),
            "Unexpected prompt",
        )
        check(
            [r[k] for k in ("tokens", "input", "width", "slot")] == fp,
            "Mismatched batch",
        )


def collect_all(model, folder, out):
    import collect

    collect.prepare(12)
    out.mkdir(exist_ok=True, parents=True)
    ref = register(model, folder)
    ids = inputs(model)
    check(l.check_inputs(ids) == ref["separators"], "Separator mismatch")
    loaded = collect.load(folder)
    check(
        loaded[-1] == ref["stops"] and loaded[2].pad_token_id == ref["pad"],
        "Special tokens changed",
    )
    print("Verified", model, flush=True)
    for form in l.FORMS:
        path = out / (form + ".json")
        qs = list(l.panel((form,)))
        codes, actual = collect.encode(loaded[2], qs, loaded[3])
        check(codes == ref["codes"] and actual == ids[form], "Unexpected model inputs")
        if path.exists():
            validate(json.loads(path.read_bytes()), qs, ids[form])
            print("Already saved", form, flush=True)
            continue
        start = time.monotonic()
        result = list(collect.batch(loaded, qs))
        validate(result, qs, actual)
        with path.open("xb") as f:
            f.write((l.c.compact(result) + "\n").encode())
        print(
            "Saved", form, len(result), round(time.monotonic() - start, 1), flush=True
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=l.MODELS)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    collect_all(args.key, args.folder, args.out)
