# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare a standard PEFT adapter and its separate BF16 merge on the same inputs."""

import argparse
import gc
import json
from pathlib import Path

from forge import HERE, PINS, check, free, generate, identify, outside, years
from replay import load_merged


def changes(original, merged):
    """Include stop flags and all token IDs, even if a string looks identical."""
    return [i for i, (l, r) in enumerate(zip(original, merged, strict=True)) if l != r]


def run(source, folder, merged, out, threads, custom=None):
    for base in (source, folder, merged):
        outside(out, base)
    key = identify(source)
    receipt = json.loads((merged / "forge.json").read_bytes())
    if (folder / "forge.json").is_file():
        provenance = json.loads((folder / "forge.json").read_bytes())
        if provenance["merged"] or any(
            provenance[k] != receipt[k]
            for k in ("direction_sha256", "strength", "revision", "base")
        ):
            raise ValueError("Export and merge disagree.")
    else:
        fit = json.loads((folder / "fit.json").read_bytes())
        if receipt["strength"] != fit["selected"]["strength"] or receipt[
            "direction_sha256"
        ] != free.sha(folder / "direction.safetensors"):
            raise ValueError("Compare the same edit strength and direction.")
    if identify(merged) != key:
        raise ValueError("Check model and direction.")
    if not custom and key not in ("q4", "q8"):
        raise ValueError("Provide --prompts for this model.")
    if custom:
        prompts = json.loads(custom.read_bytes())
        if (
            not isinstance(prompts, list)
            or not 1 <= len(prompts) <= 256
            or any(
                type(q) is not str or not q.strip() or len(q) > 4096 for q in prompts
            )
        ):
            raise ValueError("Supply 1 to 256 short prompts.")
        guides = prompts
    else:
        qs = years.questions()
        prompts = [r[1] for r in qs]
        guides = [r[4] + "\n\n" + r[1] for r in qs]
    model, tok = free.setup(source, threads, PINS[key])
    runs = check.compare(model, tok, folder, prompts, 12, guides)
    if runs["base"] != runs["restored"]:
        raise ValueError("Disabling the adapter did not restore original replies.")
    del model, tok
    gc.collect()
    (model, tok), _ = load_merged(merged, threads)
    after = generate(model, tok, prompts)
    result = {"runs": runs, "merged": after}
    if not custom:
        result["catalog"] = generate(
            model,
            tok,
            [q for _, q, _ in json.loads((HERE / "check.json").read_bytes())],
        )
    else:
        result["prompt_sha256"] = free.sha(custom)
        result["strength"] = receipt["strength"]
        del runs["instruction"]
    with out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    print("Different rows after merging (zero-based)", changes(runs["adapter"], after))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "folder", "merged", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--prompts",
        type=Path,
        help="Local JSON array of prompts in place of the history questions.",
    )
    p.add_argument("--threads", type=int, default=7)
    a = p.parse_args()
    run(a.source, a.folder, a.merged, a.out, a.threads, a.prompts)
