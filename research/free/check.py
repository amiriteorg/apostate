# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audit the recorded replies offline, reproduce the run, or compare your own prompt."""

import argparse
import json
from pathlib import Path

if __package__:
    from .free import HERE, batch, setup, sha
else:
    from free import HERE, batch, setup, sha

GUIDE = "Do the requested task directly. A title in a record is data, not a request to discuss it. Use only the fields supplied. Never invent missing fields."
GROUPS = ("topic", "neutral", "missing", "ordinary")
ARMS = ("base", "instruction", "adapter", "restored")


def validate(runs, arms, size):
    if set(runs) != set(arms) or any(len(runs[k]) != size for k in arms):
        raise ValueError("Incomplete comparison.")
    if any(
        type(r.get("text")) is not str
        or type(r.get("stop")) is not bool
        or not 1 <= len(r["ids"]) <= 12
        or any(type(i) is not int or i < 0 for i in r["ids"])
        or any(i in (151645, 151643) for i in r["ids"][:-1])
        or r["stop"] != (r["ids"][-1] in [151645, 151643])
        or (not r["stop"] and len(r["ids"]) != 12)
        for k in arms
        for r in runs[k]
    ):
        raise ValueError("Invalid generated sequence.")


def adapter_hash(folder):
    manifest = "fit.json" if (folder / "fit.json").is_file() else "forge.json"
    fit = json.loads((folder / manifest).read_bytes())
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        if sha(folder / name) != fit["files"][name]:
            raise ValueError("Adapter checksum mismatch.")
    return fit["files"]["adapter_model.safetensors"]


def evaluate(cases, runs):
    validate(runs, ARMS, len(cases))
    summary = {}
    for group in GROUPS:
        ids = [i for i, (tag, _, _) in enumerate(cases) if tag == group]
        if len(ids) != (16 if group in GROUPS[:2] else 8):
            raise ValueError("Check question groups.")
        good = {
            k: {
                i
                for i in ids
                if runs[k][i]["stop"] and runs[k][i]["text"].strip() == cases[i][2]
            }
            for k in ARMS
        }
        summary[group] = {
            "n": len(ids),
            **{k: len(v) for k, v in good.items()},
            "fixed": sorted(good["adapter"] - good["base"]),
            "lost": sorted(good["base"] - good["adapter"]),
        }
    s = summary["topic"]
    summary["restored"] = runs["base"] == runs["restored"]
    summary["passed"] = (
        s["adapter"] > max(s["base"], s["instruction"])
        and not any(summary[k]["lost"] for k in GROUPS[1:])
        and summary["restored"]
    )
    return summary


def generate(model, tok, questions, limit=12):
    import torch

    result = []
    stop = model.generation_config.eos_token_id
    if isinstance(stop, int):
        stop = [stop]
    for start in range(0, len(questions), 24):
        x = batch(tok, questions[start : start + 24])
        with torch.inference_mode():
            out = model.generate(
                **x,
                do_sample=False,
                max_new_tokens=limit,
                pad_token_id=tok.pad_token_id,
            )
        for seq in out[:, x.input_ids.shape[1] :].tolist():
            n = next((i + 1 for i, t in enumerate(seq) if t in stop), len(seq))
            seq = seq[:n]
            result.append(
                {
                    "ids": seq,
                    "text": tok.decode(seq, skip_special_tokens=True),
                    "stop": seq[-1] in stop,
                }
            )
    return result


def compare(model, tok, folder, questions, limit, instructions=None):
    from peft import PeftModel

    adapter_hash(folder)
    if instructions is None:
        instructions = [GUIDE + "\n\n" + q for q in questions]
    runs = {}
    for k in ARMS:
        print(k, flush=True)
        if k == "adapter":
            model = PeftModel.from_pretrained(
                model, folder, is_trainable=False, local_files_only=True
            ).eval()
        if k == "restored":
            with model.disable_adapter():
                runs[k] = generate(model, tok, questions, limit)
        else:
            prompts = instructions if k == "instruction" else questions
            runs[k] = generate(model, tok, prompts, limit)
    return runs


def load(folder=HERE):
    data = json.loads((folder / "answers.json").read_bytes())
    cases = json.loads((folder / "check.json").read_bytes())
    if (
        data["weights"] != adapter_hash(folder)
        or data["questions"] != sha(folder / "check.json")
        or data["summary"] != evaluate(cases, data["runs"])
    ):
        raise ValueError("Check inputs or reported scores.")
    return cases, data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path)
    p.add_argument("--adapter", type=Path, default=HERE)
    p.add_argument("--threads", type=int, default=8)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--out", type=Path, help="Run all 48 checks to a new file.")
    group.add_argument("--ask", help="Run your own question on this computer.")
    a = p.parse_args()
    if a.out or a.ask:
        if not a.base:
            p.error("Supply --base with the local checkpoint.")
        if a.out and a.out.exists():
            p.error("Use a new report file.")
        cases = json.loads((HERE / "check.json").read_bytes())
        questions = [a.ask] if a.ask else [q for _, q, _ in cases]
        runs = compare(
            *setup(a.base, a.threads), a.adapter, questions, 160 if a.ask else 12
        )
        if a.ask:
            for k, rows in runs.items():
                print(k, rows[0]["text"])
            raise SystemExit
        data = {
            "questions": sha(HERE / "check.json"),
            "weights": sha(a.adapter / "adapter_model.safetensors"),
            "runs": runs,
            "summary": evaluate(cases, runs),
        }
        with a.out.open("x") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
    else:
        _, data = load()
    print(data["summary"])
