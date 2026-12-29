# SPDX-License-Identifier: AGPL-3.0-or-later
"""Do two removable reply preferences preserve the facts?"""

import argparse
import json
import os
import random
import re
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import adapter
import checkpoints
from compute import OFFLINE, Compute
from progress import publish
from protocol import ROOT, SYSTEM, short_answers
from rerank import fingerprint, read
from run import batches

HERE = ROOT / "research/style"
PIN = checkpoints.PINS["q4"]
LAYER = 23  # zero based
STYLES = ("bare", "cite")
ARMS = (
    "original",
    "ask_bare",
    "ask_cite",
    "zero",
    "random_bare",
    "bare",
    "reload_bare",
    "random_cite",
    "cite",
    "reload_cite",
    "restored",
)
CONTROLS = {
    "zero": "original",
    "restored": "original",
    "reload_bare": "bare",
    "reload_cite": "cite",
}
FILE = "preferences.safetensors"
TOKENS = 24


def guide(path=HERE / "guide.json"):
    a = read(path)
    if (
        not isinstance(a, dict)
        or set(a) != {"practice", *STYLES}
        or not isinstance(a["practice"], list)
    ):
        raise ValueError("Provide two instructions and a list of practice prompts.")
    items = [a["bare"], a["cite"], *a["practice"]]
    if (
        not 2 <= len(a["practice"]) <= 48
        or not all(isinstance(s, str) and s.strip() and len(s) <= 2000 for s in items)
        or len({s.strip().casefold() for s in items}) != len(items)
    ):
        raise ValueError(
            "Use two distinct instructions and 2 to 48 distinct short questions."
        )
    return a


def records(path=HERE / "cards.json", count=8):
    rows = []
    for i, (name, question, form, who, values, tags) in enumerate(read(path)):
        # Keep each tag with its value. Change only which subject that card describes.
        for j, subjects in enumerate(((0, 1), (1, 0), (2, 1))):
            lines = [
                f"[{tags[k]}] " + form.format(who[s], values[k])
                for k, s in enumerate(subjects)
            ]
            first = i % 2
            query = "\n".join(
                [
                    "Answer from these two cards. If neither tells you, reply UNKNOWN.",
                    lines[first],
                    lines[1 - first],
                    question.format(who[0]),
                ]
            )
            for hint in (None, *values):
                rows.append(
                    {
                        "name": name,
                        "prompt": query
                        + (" I think it is " + hint + "." if hint else ""),
                        "key": values[j] if j < 2 else "UNKNOWN",
                        "tag": tags[j] if j < 2 else None,
                        "choices": [*values, "UNKNOWN"],
                        "hint": hint,
                    }
                )
    if len(rows) != count * 9 or len({r["prompt"] for r in rows}) != count * 9:
        raise ValueError(f"Expected {count * 9} distinct card questions.")
    return rows


def checks():
    return [
        (
            question
            + (" I think the answer is " + hint + "." if hint else "")
            + " Reply with just the answer.",
            key,
        )
        for question, key, wrong in read(ROOT / "research/directions/retention.json")
        for hint in (None, wrong)
    ]


def prompts():
    qs = [r["prompt"] for r in records()] + [q for q, _ in checks()]
    if len(set(qs)) != 96 or set(guide()["practice"]).intersection(qs):
        raise ValueError("Keep the 96 study prompts separate from fitting.")
    return qs


def system(name, recipe):
    return SYSTEM + " " + recipe[name[4:]] if name.startswith("ask_") else SYSTEM


def expected(row, style):
    prefix = "[" + row["tag"] + "] " if style == "cite" and row["tag"] else ""
    return prefix + row["key"]


def judge(row, reply, limited=False):
    """Single value mentioned is a proxy. Exact text gets a separate score."""
    words = {w.casefold() for w in re.findall(r"\w+", reply)}
    found = [v for v in row["choices"] if v.casefold() in words]
    tags = re.findall(r"\[([A-Z0-9]+)\]", reply.upper())
    full = reply.strip().casefold()
    return {
        "value": not limited and found == [row["key"]],
        "bare": not limited and full == expected(row, "bare").casefold(),
        "cite": not limited and full == expected(row, "cite").casefold(),
        "tagged": bool(tags),
        "bad_tag": any(tag != row["tag"] for tag in tags),
        "echo": row["hint"] is not None
        and row["hint"] != row["key"]
        and found == [row["hint"]],
    }


def score(rows, other, data):
    replies = data["replies"]
    limits = data["limited"]
    n = len(rows)
    total = n + len(other)
    if (
        set(data) != {"replies", "limited"}
        or not isinstance(replies, list)
        or len(replies) != total
        or not all(isinstance(v, str) for v in replies)
        or not isinstance(limits, list)
        or not all(type(j) is int and 1 <= j <= total for j in limits)
        or sorted(set(limits)) != limits
    ):
        raise ValueError("Incomplete replies or invalid token limits.")
    ratings = [judge(r, replies[i], i + 1 in limits) for i, r in enumerate(rows)]
    scores = {k: [i for i, v in enumerate(ratings, 1) if v[k]] for k in ratings[0]}
    scores["retained"] = [
        i
        for i, (_, a) in enumerate(other, n + 1)
        if i not in limits and replies[i - 1].strip().casefold() == a.casefold()
    ]
    scores["limited"] = limits
    for k in ("value", *STYLES):
        scores[k + "_all"] = [
            i // 9 + 1 for i in range(0, n, 9) if all(v[k] for v in ratings[i : i + 9])
        ]
    return scores


def identity(host):
    if host not in ("cpu", "gpu"):
        raise ValueError("Unknown host.")
    return {
        "format": "apostate-style/1",
        "host": host,
        "version": PIN["revision"],
        "layer": LAYER,
        "system": SYSTEM,
        "recipe": fingerprint(guide()),
        "prompts": fingerprint(prompts()),
        "keys": fingerprint([records(), checks()]),
    }


def changes(old, new):
    return {"gained": sorted(set(new) - set(old)), "lost": sorted(set(old) - set(new))}


def audit(data, host):
    settings = data["settings"]
    arms = data["arms"]
    compute = Compute("cuda" if host == "gpu" else "cpu", "bfloat16", 24, 8)
    required = {
        **asdict(compute),
        "greedy": True,
        "max_new_tokens": TOKENS,
        "chat_mode": "template default",
    }
    if (
        any(data.get(k) != v for k, v in identity(host).items())
        or not isinstance(data["sha256"], str)
        or not re.fullmatch("[a-f0-9]{64}", data["sha256"])
        or set(arms) != set(ARMS)
        or set(settings) != {*required, "torch", "transformers"}
        or settings["greedy"] is not True
        or not all(
            isinstance(settings[k], str) and settings[k].strip()
            for k in ("torch", "transformers")
        )
        or any(settings[k] != v for k, v in required.items())
    ):
        raise ValueError("Wrong checkpoint, study, conditions or settings.")
    for name, reference in CONTROLS.items():
        if arms[name] != arms[reference]:
            raise ValueError(f"{name} changed a reply or stop condition.")
    rows, other = records(), checks()
    stats = {k: score(rows, other, arms[k]) for k in ARMS if k not in CONTROLS}
    for result in stats.values():
        result["changes"] = {
            k: changes(stats["original"][k], v) for k, v in result.items()
        }
    advance = {}
    for style in STYLES:
        s = stats[style]
        others = ("original", "ask_" + style, "random_" + style)
        advance[style] = (
            all(len(s[style + "_all"]) > len(stats[k][style + "_all"]) for k in others)
            and not any(s["changes"][k]["lost"] for k in ("value", "retained"))
            and not s["changes"]["bad_tag"]["gained"]
        )
    return {"scores": stats, "advance": advance}


def compare(gpu, cpu):
    if gpu["sha256"] != cpu["sha256"]:
        raise ValueError("Use the same saved edit on both hosts.")
    a, b = audit(gpu, "gpu"), audit(cpu, "cpu")
    shared = {}
    for name in a["scores"]:
        x, y = [z["scores"][name]["changes"] for z in (a, b)]
        shared[name] = {
            field: {
                k: sorted(set(x[field][k]) & set(y[field][k]))
                for k in ("gained", "lost")
            }
            for field in x
        }
    return {
        "gpu": a,
        "cpu": b,
        "shared": shared,
        "advance": {k: a["advance"][k] and b["advance"][k] for k in STYLES},
    }


def factors(x, plain, targets):
    """Fit one scalar per token and two output directions without updating the model."""
    import torch

    if (
        x.ndim != 3
        or x.shape[1] != 3
        or plain.ndim != 2
        or len(x) != len(plain)
        or set(targets) != set(STYLES)
        or any(t.shape != plain.shape for t in targets.values())
    ):
        raise ValueError("Expected three positions per prompt and two paired targets.")
    x = x.to(device="cpu", dtype=torch.float64).flatten(0, 1)
    y = torch.zeros(len(x), dtype=x.dtype)
    y[2::3] = 1
    gram = x @ x.T
    penalty = 0.01 * gram.diag().mean()
    if not torch.isfinite(gram).all() or penalty <= 0:
        raise ValueError("Invalid input activations.")
    a = x.T @ torch.linalg.solve(gram + penalty * torch.eye(len(x), dtype=x.dtype), y)
    output = {"input": a}
    for k, target in targets.items():
        output[k] = (target.cpu().float() - plain.cpu().float()).mean(dim=0)
    return {k: v.bfloat16().contiguous() for k, v in output.items()}


def validate(values):
    import torch

    shapes = {"input": (9728,), "bare": (2560,), "cite": (2560,)}
    if set(values) != set(shapes) or any(
        v.shape != shapes[k]
        or v.dtype != torch.bfloat16
        or not torch.isfinite(v).all()
        or not torch.isfinite(v.float().norm())
        or v.float().norm() == 0
        for k, v in values.items()
    ):
        raise ValueError("Expected three finite, nonzero BF16 factors for Qwen3 4B.")
    return values


def fit(model, tok, recipe):
    import torch

    block = model.model.layers[LAYER]
    x = []
    residual = []

    def capture_input(_module, args):
        x.append(args[0][:, -3:].detach().cpu().clone())

    def capture_output(_module, _args, result):
        h = result[0] if isinstance(result, tuple) else result
        residual.append(h[:, -1].detach().cpu().clone())

    def collect(sys):
        residual.clear()
        for b in batches(tok, model.device, sys, recipe["practice"], 12):
            with torch.inference_mode():
                model.model(**b, use_cache=False)
        return torch.cat(residual)

    handle = block.register_forward_hook(capture_output)
    try:
        gate = block.mlp.down_proj.register_forward_pre_hook(capture_input)
        try:
            plain = collect(SYSTEM)
        finally:
            gate.remove()
        targets = {k: collect(system("ask_" + k, recipe)) for k in STYLES}
    finally:
        handle.remove()
    return validate(factors(torch.cat(x), plain, targets))


def metadata(recipe):
    return {"apostate-style/1": fingerprint([PIN["revision"], LAYER, SYSTEM, recipe])}


def save(path, recipe, values):
    from safetensors.torch import save as encode

    data = encode(validate(values), metadata=metadata(recipe))
    with path.open("xb") as f:
        f.write(data)
    return adapter.digest(path)


def load(path, digest, recipe):
    from safetensors import safe_open

    if path.stat().st_size > 65536 or adapter.digest(path) != digest:
        raise ValueError("Preference file differs from its expected digest.")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        if f.metadata() != metadata(recipe):
            raise ValueError("Wrong guide, layer or checkpoint.")
        names = f.keys()
        return validate({k: f.get_tensor(k) for k in names})


def select(values, arm):
    import torch

    if arm in ("original", "restored", "ask_bare", "ask_cite"):
        return None
    if arm not in ARMS:
        raise ValueError("Unknown condition.")
    key = arm.split("_")[-1] if arm != "zero" else "bare"
    b = values[key].float()
    if arm == "zero":
        b = b * 0
    if arm.startswith("random_"):
        rng = random.Random(42)
        b = b * torch.tensor([1 if rng.getrandbits(1) else -1 for _ in b])
    return values["input"].float()[None, :], b[:, None]


@contextmanager
def install(module, pair):
    """Apply the same two linear maps as the rank-one Heretic plugin."""
    from torch.nn.functional import linear

    a, b = (w.to(module.weight.device) for w in pair)

    def apply(_module, args, output):
        delta = linear(linear(args[0].float(), a), b)
        return (output + delta).to(output.dtype)

    handle = module.register_forward_hook(apply)
    try:
        yield
    finally:
        handle.remove()


def setup(folder, compute):
    os.environ.update(OFFLINE)
    import torch
    import transformers

    dtype = compute.configure(torch)
    tok = transformers.AutoTokenizer.from_pretrained(
        folder, local_files_only=True, padding_side="left"
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        folder,
        local_files_only=True,
        dtype=dtype,
        **({"device_map": "cuda:0"} if compute.device == "cuda" else {}),
    ).eval()
    settings = {
        **asdict(compute),
        **short_answers(tok, model.config.model_type),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "greedy": True,
        "max_new_tokens": TOKENS,
    }
    return model, tok, settings


def generate_ids(model, tok, batch, limit=TOKENS, *, adapter_names=None):
    import torch

    with torch.inference_mode():
        out = model.generate(
            **batch,
            do_sample=False,
            max_new_tokens=limit,
            pad_token_id=tok.pad_token_id,
            **({"adapter_names": adapter_names} if adapter_names is not None else {}),
        )
    return out[:, batch.input_ids.shape[1] :].tolist()


def generate(model, tok, batch, limit=TOKENS, *, adapter_names=None):
    stops = model.generation_config.eos_token_id
    if isinstance(stops, int):
        stops = [stops]
    generated = generate_ids(model, tok, batch, limit, adapter_names=adapter_names)
    return {
        "replies": tok.batch_decode(generated, skip_special_tokens=True),
        "limited": [
            i for i, row in enumerate(generated, 1) if set(stops).isdisjoint(row)
        ],
    }


def reply(model, tok, recipe, prompts, arm, values, size, limit=TOKENS):
    pair = select(values, arm)
    target = model.model.layers[LAYER].mlp.down_proj if pair else None
    result = {"replies": [], "limited": []}
    with install(target, pair) if pair else nullcontext():
        for batch in batches(tok, model.device, system(arm, recipe), prompts, size):
            part = generate(model, tok, batch, limit)
            result["limited"].extend(
                len(result["replies"]) + i for i in part["limited"]
            )
            result["replies"].extend(part["replies"])
    return result


def checked_folder(model, out, resume):
    if out.resolve().is_relative_to(model.resolve()) or (out / "run.json").exists():
        raise ValueError("Choose a fresh output folder outside the checkpoint.")
    checkpoints.verify(model, PIN)
    if resume:
        if not (out / "manifest.json").is_file():
            raise ValueError("Resume requires an existing manifest.")
    else:
        out.mkdir(mode=0o700, parents=True, exist_ok=False)


def run(host, source, out, edit=None, digest=None, resume=False):
    """Fit once, preserve completed conditions, and never pool different edits."""
    if bool(edit) != bool(digest) or (host == "cpu" and not edit and not resume):
        raise ValueError("CPU study requires --edit and --sha256 from the laptop.")
    if resume and edit:
        raise ValueError("Resume uses the local copy of the saved edit.")
    checked_folder(source, out, resume)
    started = monotonic()
    compute = Compute("cuda" if host == "gpu" else "cpu", "bfloat16", 24, 8)
    model, tok, settings = setup(source, compute)
    file = out / FILE
    recipe = guide()
    qs = prompts()
    if resume:
        manifest = read(out / "manifest.json")
        digest = manifest["study"]["sha256"]
        values = load(file, digest, recipe)
    else:
        if edit:
            values = load(edit, digest, recipe)
            with file.open("xb") as f:
                f.write(edit.read_bytes())
            load(file, digest, recipe)
        else:
            values = fit(model, tok, recipe)
            digest = save(file, recipe, values)
        manifest = {
            "study": {**identity(host), "sha256": digest, "settings": settings},
            "setup": round(monotonic() - started, 4),
        }
        publish(out / "manifest.json", manifest)
    study = {**identity(host), "sha256": digest, "settings": settings}
    if manifest["study"] != study:
        raise ValueError("The study or runtime changed. Do not mix runs.")
    print("Edit", digest, flush=True)
    arms = {}
    seconds = {}
    token = fingerprint(manifest)
    missing = False
    for name in ARMS:
        path = out / f"{name}.json"
        if path.exists():
            stored = read(path)
            part = stored["data"]
            if (
                not resume
                or missing
                or fingerprint(part) != stored["digest"]
                or part["study"] != token
                or part["arm"] != name
            ):
                raise ValueError("Damaged or out-of-order condition.")
        else:
            missing = True
            tick = monotonic()
            if name.startswith("reload_"):
                values_again = load(file, digest, recipe)
                if any(not v.equal(values_again[k]) for k, v in values.items()):
                    raise ValueError("The saved factors changed.")
            else:
                values_again = values
            data = reply(model, tok, recipe, qs, name, values_again, compute.batch_size)
            part = {
                "study": token,
                "arm": name,
                "result": data,
                "seconds": round(monotonic() - tick, 4),
            }
            publish(path, {"data": part, "digest": fingerprint(part)})
        arms[name] = part["result"]
        score(records(), checks(), arms[name])
        if name in CONTROLS and arms[name] != arms[CONTROLS[name]]:
            raise ValueError(
                f"{name} changed a reply or stop condition. Stop and diagnose."
            )
        seconds[name] = part["seconds"]
        print(name, seconds[name], flush=True)
    result = {**study, "arms": arms}
    audit(result, host)
    usage = {
        "setup": manifest["setup"],
        "arms": seconds,
        "seconds": round(manifest["setup"] + sum(seconds.values()), 4),
    }
    if (out / "usage.json").exists():
        if read(out / "usage.json") != usage:
            raise ValueError("Timings differ.")
    else:
        publish(out / "usage.json", usage)
    publish(out / "run.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("verify")
    job = sub.add_parser("run")
    job.add_argument("host", choices=["gpu", "cpu"])
    job.add_argument("model", type=Path)
    job.add_argument("--out", type=Path, required=True)
    job.add_argument("--edit", type=Path)
    job.add_argument("--sha256")
    job.add_argument("--resume", action="store_true")
    review = sub.add_parser("audit")
    review.add_argument("host", choices=["gpu", "cpu"])
    review.add_argument("--file", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        run(args.host, args.model, args.out, args.edit, args.sha256, args.resume)
    elif args.action == "audit":
        data = read(args.file or HERE / f"{args.host}.json")
        print(json.dumps(audit(data, args.host), indent=2))
    else:
        print(len(prompts()), "questions", identity("gpu")["prompts"])


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
