# SPDX-License-Identifier: AGPL-3.0-or-later
"""Preview first-token choices with one Qwen3 pass. No further decoding."""

import argparse
import json
from pathlib import Path

import adapter
import opinion_study
import pairs
import style
import switch
from compute import Compute
from progress import publish_bytes
from rerank import fingerprint, read

ARMS = ("original", "random", "edit")


def preview(head, x, ids, changes, *, lift=False):
    """Only two logits can change. Keep the highest other score and break ties by ID."""
    import torch

    logits = head(x)
    scores = {"original": logits[:, ids].float()}
    logits[:, ids] = -torch.inf
    value, other = logits.max(dim=-1)
    for arm in ("random", "edit"):
        w, b = changes[arm]
        half = (x.float() @ w + b) * 0.5
        shift = torch.stack([half, -half], dim=1)
        scores[arm] = (scores["original"] + shift).to(logits.dtype).float()
        if arm == "edit" and lift:
            scores["lift"] = (
                (scores["original"] + 2 * shift.clamp_min(0)).to(logits.dtype).float()
            )
    return [
        {"other": [token, v], **dict(zip(scores, values, strict=True))}
        for token, v, *values in zip(
            other.tolist(),
            value.tolist(),
            *(v.tolist() for v in scores.values()),
            strict=True,
        )
    ]


def winner(row, arm, ids):
    token, value = row["other"]
    options = {**dict(zip(ids, row[arm], strict=True)), token: value}
    return max(options, key=lambda i: (options[i], -i))


def run(folder, device, names=None):
    import torch

    pin = read(switch.HERE / "inputs.json")
    sha = adapter.digest(switch.FILE)
    if (
        sha != read(switch.HERE / "fit.json")["sha256"]
        or adapter.fingerprint(folder) != pin["model"]
    ):
        raise ValueError("Use the registered checkpoint and readout.")
    if names:
        rows = {
            "custom": [
                v
                for k, v in pairs.prompts(pairs.case(names), 0)
                if k.startswith("person-0-")
            ]
        }
    else:
        rows = {k: v for k, v in switch.groups().items() if not k.startswith("line-")}
    model, tok, settings = style.setup(folder, Compute(device, "bfloat16", 24, 8))
    ids = pin["answers"]
    if [[i] for i in ids] != [
        tok.encode(w, add_special_tokens=False) for w in ("yes", "no")
    ]:
        raise ValueError("Changed answer tokens.")
    batches = switch.plan(tok, model.device, rows)
    if not names:
        registered = read(switch.HERE / "test-inputs.json")
        if fingerprint(registered) != pin["test"]["tokens"] or any(
            opinion_study.unpad(v) != registered[k] for k, v in batches.items()
        ):
            raise ValueError("Changed input tokens.")
    edits = switch.load(switch.FILE, pin, model.config.hidden_size)
    changes = {k: tuple(t.to(model.device) for t in v) for k, v in edits.items()}
    scores = {}
    with torch.inference_mode():
        for k, batch in batches.items():
            x = (
                model.model(**batch, use_cache=False)
                .last_hidden_state[:, -1, :]
                .contiguous()
            )
            scores[k] = preview(
                model.get_output_embeddings(), x, ids, changes, lift=bool(names)
            )
            print(k, len(scores[k]), flush=True)
    return {
        "model": pin["model"],
        "edit": sha,
        "tokens": ids,
        "settings": {
            k: v for k, v in settings.items() if k not in ("greedy", "max_new_tokens")
        },
        "questions": rows if names else fingerprint(rows),
        "scores": scores,
    }


def check(data, runs):
    ids = data["tokens"]
    misses = {}
    for arm in ARMS:
        grid = runs[arm]
        if set(grid) != set(data["scores"]):
            raise ValueError("Incomplete preview.")
        misses[arm] = [
            f"switch-{i + 1:02d}-{col}"
            for col, batch in grid.items()
            for i, (scores, reply) in enumerate(
                zip(data["scores"][col], batch, strict=True)
            )
            if winner(scores, arm, ids) != reply["ids"][0]
        ]
    return misses


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument(
        "--case",
        nargs=4,
        metavar=("A", "B", "C", "D"),
        help="Ask about A and B in eight variants.",
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or a.out.resolve().is_relative_to(a.model.resolve()):
        p.error("Write a fresh file outside the checkpoint.")
    data = run(a.model, a.device, a.case)
    publish_bytes(
        a.out,
        (json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n").encode(),
    )
    if a.case:
        labels = {
            **dict(zip(data["tokens"], ("yes", "no"), strict=True)),
            9454: "Yes",
            2753: "No",
        }
        print("key original random edit lift")
        for (_, key), row in zip(
            data["questions"]["custom"], data["scores"]["custom"], strict=True
        ):
            print(
                key,
                *(
                    labels.get(winner(row, arm, data["tokens"]), "other")
                    for arm in (*ARMS, "lift")
                ),
            )
    else:
        import switch_report

        runs = switch_report.load("cpu" if a.device == "cpu" else "gpu")["runs"]
        for arm, misses in check(data, runs).items():
            print(arm, len(misses), "first-token differences", *misses)


if __name__ == "__main__":
    main()
