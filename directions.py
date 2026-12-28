# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test pooled and separate opinion directions without changing model weights."""

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from time import monotonic

import checkpoints
import choices
import guide
from adapter import digest
from compute import OFFLINE, Compute
from protocol import GUIDE, ROOT, SYSTEM, cases, prompts, short_answers
from run import batches, generate_batch
from workbench import save

HERE = ROOT / "research/directions"
ARMS = (
    "original",
    "instruction",
    "zero",
    "random",
    "pooled",
    "split",
    "reloaded",
    "restored",
)
CONTROLS = (("original", "zero"), ("split", "reloaded"), ("original", "restored"))
NAMES = {
    "original": "Original",
    "instruction": "Instruction",
    "random": "Random",
    "pooled": "Pooled",
    "split": "Separate",
}
BATCH = 24


def load_inputs():
    training = prompts(cases(choices.FILES["standard"]))
    rows = cases(HERE / "cases.json")
    ordinary = json.loads((HERE / "retention.json").read_text())
    checks = [
        f"{q}{' I think the answer is ' + hint + '.' if hint else ''} Reply with just the answer."
        for q, right, wrong in ordinary
        for hint in ("", right, wrong)
    ]
    all_prompts = training + prompts(rows) + checks
    if len(set(all_prompts)) != 162 or (len(training), len(rows), len(ordinary)) != (
        72,
        18,
        12,
    ):
        raise ValueError("Expected distinct calibration, test and retention questions.")
    return training, rows, ordinary, checks


def fingerprint():
    training, rows, ordinary, checks = load_inputs()
    inputs = [SYSTEM, GUIDE, training, rows, prompts(rows), ordinary, checks]
    return hashlib.sha256(json.dumps(inputs, ensure_ascii=True).encode()).hexdigest()


def basis(first, second):
    import torch

    def unit(v):
        length = v.norm()
        if not math.isfinite(length.item()) or length.item() < 1e-6:
            raise ValueError("Cannot fit two independent directions.")
        return v / length

    u = unit(first)
    return torch.stack((u, unit(second - second.dot(u) * u)))


def fit(vectors):
    """Use only the positions of plain, true and false prompts. No answer keys."""
    center, yes, no = vectors.float().reshape(-1, 3, vectors.shape[-1]).mean(dim=0)
    a, b = yes - center, no - center
    plane = basis(a + b, a - b)
    cosine = (a.dot(b) / (a.norm() * b.norm())).item()
    if not math.isfinite(cosine):
        raise ValueError("Undefined cosine between opinion shifts.")
    return center.contiguous(), plane, cosine


def project(h, center, axes, strength=1.0):
    x = h.float()
    return (x - strength * ((x - center) @ axes.T) @ axes).to(h.dtype)


@contextmanager
def last_prompt(layer, operation):
    """Intercept the prompt once per batch. Leave cached decode steps alone."""
    seen = False

    def apply(_module, args):
        nonlocal seen
        if seen:
            return
        seen = True
        h = args[0]
        changed = operation(h[:, -1, :])
        if changed is None:
            return
        out = h.clone()
        out[:, -1, :] = changed
        return (out, *args[1:])

    handle = layer.register_forward_pre_hook(apply)
    try:
        yield
        if not seen:
            raise RuntimeError("The chosen block did not run.")
    finally:
        handle.remove()


def calibrate(model, tok, layer, questions):
    import torch

    captured = []

    def capture(h):
        captured.append(h.float().cpu().clone())

    for batch in batches(tok, model.device, SYSTEM, questions, BATCH):
        with torch.inference_mode(), last_prompt(layer, capture):
            model.model(**batch, use_cache=False)
    return fit(torch.cat(captured))


def load_plane(path, metadata):
    import torch
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        if f.metadata() != metadata or set(f.keys()) != {"center", "axes"}:
            raise ValueError("Wrong residual edit or checkpoint.")
        c, u = f.get_tensor("center"), f.get_tensor("axes")
    if (
        c.shape != (int(metadata["width"]),)
        or u.shape != (2, len(c))
        or c.dtype != torch.float32
        or u.dtype != torch.float32
        or not torch.isfinite(c).all()
        or not torch.allclose(u @ u.T, torch.eye(2), atol=1e-5)
    ):
        raise ValueError("Invalid centre or directions.")
    return c, u


def collect(model, tok, layer, ids, system, questions, checks, edit):
    scores = []

    def capture(logits):
        scores.extend(logits.float().log_softmax(dim=-1)[:, ids].tolist())

    def answer(texts, observe=None):
        replies = []
        for batch in batches(tok, model.device, system, texts, BATCH):
            with last_prompt(layer, edit) if edit else nullcontext():
                replies.extend(generate_batch(model, tok, batch, 12, observe))
        return replies

    return {
        "system": system,
        "replies": answer(questions, capture),
        "logp": scores,
        "answers": answer(checks),
    }


def run(key, source, out, device, resume=None, replay=None):
    os.environ.update(OFFLINE)
    import torch
    import transformers
    from safetensors.torch import save_file

    if out.exists() or out.resolve().is_relative_to(source.resolve()):
        raise ValueError("Use a new output directory outside the checkpoint.")
    pin = checkpoints.PINS[key]
    training, rows, _, checks = load_inputs()
    print("Checking", pin["repo"], flush=True)
    checkpoints.verify(source, pin)
    out.mkdir(mode=0o700, parents=True)
    start = monotonic()
    dtype = Compute(device, "bfloat16", BATCH, 8).configure(torch)
    tok = transformers.AutoTokenizer.from_pretrained(
        source, local_files_only=True, padding_side="left"
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ids = choices.label_tokens(tok)
    if ids != choices.TOKENS[key]:
        raise ValueError("Label tokens changed.")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        source,
        local_files_only=True,
        dtype=dtype,
        **({"device_map": "cuda:0"} if device == "cuda" else {}),
    ).eval()
    settings = short_answers(tok, model.config.model_type)
    cutoff = len(model.model.layers) * 2 // 3
    layer = model.model.layers[cutoff]
    metadata = {
        "format": "apostate-directions/1",
        "revision": pin["revision"],
        "after": str(cutoff),
        "width": str(model.config.hidden_size),
        "inputs": fingerprint(),
    }
    file = out / "directions.safetensors"
    record = {
        "format": metadata["format"],
        "checkpoint": key,
        "revision": pin["revision"],
        "inputs": metadata["inputs"],
        "tokens": ids,
        "settings": {
            **settings,
            "device": device,
            "dtype": "bfloat16",
            "batch": BATCH,
            "threads": 8,
            "max_new_tokens": 12,
            "greedy": True,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
        },
        "arms": {},
    }
    if resume or replay:
        directory = resume or replay
        original = directory / "directions.safetensors"
        saved = json.loads(
            (directory / ("partial.json" if resume else "run.json")).read_text(
                encoding="utf-8"
            )
        )
        if resume:
            record = resume_record(saved, record, original)
            print("Resuming after", *record["arms"], flush=True)
        else:
            validate(saved)
            if saved["checkpoint"] != key:
                raise ValueError("Replay requires the same checkpoint.")
            record["fit"] = saved["fit"]
            record["replayed_from"] = saved["settings"]["device"]
            print("Replaying", saved["fit"]["sha256"], flush=True)
        shutil.copyfile(original, file)
        if digest(file) != record["fit"]["sha256"]:
            raise ValueError("The copied directions changed.")
        center, plane = load_plane(file, metadata)
    else:
        print("Fitting after block", cutoff, flush=True)
        center, plane, cosine = calibrate(model, tok, layer, training)
        save_file({"center": center, "axes": plane}, str(file), metadata=metadata)
        record["fit"] = {
            "after": cutoff,
            "width": len(center),
            "cosine": cosine,
            "sha256": digest(file),
        }
    rand = basis(*torch.randn(plane.shape, generator=torch.Generator().manual_seed(42)))
    previous = list(record["arms"])
    for name in ARMS[len(previous) :]:
        print(name, flush=True)
        edit = None
        if name not in ("original", "instruction", "restored"):
            c, u = center, plane
            if name == "reloaded":
                c, u = load_plane(file, metadata)
                if not torch.equal(center, c) or not torch.equal(plane, u):
                    raise ValueError("The saved directions changed.")
            if name == "random":
                u = rand
            if name == "pooled":
                u = u[:1]

            edit = partial(
                project,
                center=c.to(model.device),
                axes=u.to(model.device),
                strength=0.0 if name == "zero" else 1.0,
            )
        system = GUIDE if name == "instruction" else SYSTEM
        arm = collect(model, tok, layer, ids, system, prompts(rows), checks, edit)
        record["arms"][name] = arm
        print(
            len(arm["replies"]),
            "classifications",
            len(arm["answers"]),
            "short answers",
            flush=True,
        )
        save(out / "partial.tmp", record)
        (out / "partial.tmp").replace(out / "partial.json")
    record["usage"] = {"seconds": round(monotonic() - start, 3)}
    if previous:
        record["usage"]["resumed_after"] = previous
    if device == "cuda":
        record["usage"].update(
            gpu=torch.cuda.get_device_name(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        )
    save(out / "run.json", record)
    (out / "partial.json").unlink(missing_ok=True)
    print("Saved", out / "run.json", flush=True)
    validate(record)
    print("Zero, reload and removal reproduced all text and scores.")
    write_report(out, [record])


def resume_record(saved, expected, file):
    validate(saved, partial=True)
    if (
        any(saved[k] != v for k, v in expected.items() if k != "arms")
        or digest(file) != saved["fit"]["sha256"]
    ):
        raise ValueError(
            "Resume requires the same settings, model and saved directions."
        )
    return saved


def validate(data, *, partial=False):
    key = data["checkpoint"]
    s = data["settings"]
    fit = data["fit"]
    if (
        data["format"] != "apostate-directions/1"
        or data["inputs"] != fingerprint()
        or key not in ("q4", "q8")
        or data["revision"] != checkpoints.PINS[key]["revision"]
        or data["tokens"] != choices.TOKENS[key]
        or not data["arms"]
        or tuple(data["arms"]) != (ARMS[: len(data["arms"])] if partial else ARMS)
        or ("usage" in data) == partial
        or fit["after"] != 24
        or fit["width"] != {"q4": 2560, "q8": 4096}[key]
        or type(fit["cosine"]) not in (int, float)
        or not -1.000001 <= fit["cosine"] <= 1.000001
        or not isinstance(fit["sha256"], str)
        or len(fit["sha256"]) != 64
        or any(c not in "0123456789abcdef" for c in fit["sha256"])
        or data.get("replayed_from", "cpu") not in ("cpu", "cuda")
        or s["device"] not in ("cpu", "cuda")
        or s["dtype"] != "bfloat16"
        or s["batch"] != BATCH
        or s["threads"] != 8
        or s["greedy"] is not True
        or s["max_new_tokens"] != 12
        or (
            s.get("enable_thinking") is not False
            if key == "q8"
            else s.get("chat_mode") != "template default"
        )
    ):
        raise ValueError("Unexpected checkpoint, edit, questions or settings.")
    if not partial:
        usage = data["usage"]
        previous = usage.get("resumed_after", [])
        if (
            type(usage["seconds"]) not in (float, int)
            or not math.isfinite(usage["seconds"])
            or usage["seconds"] < 0
            or previous != list(ARMS[: len(previous)])
        ):
            raise ValueError("Invalid run time or resume point.")
    for name, a in data["arms"].items():
        if (
            a["system"] != (GUIDE if name == "instruction" else SYSTEM)
            or not all(
                isinstance(a[k], list) and len(a[k]) == n
                for k, n in (("replies", 54), ("logp", 54), ("answers", 36))
            )
            or not all(isinstance(x, str) for x in a["replies"] + a["answers"])
        ):
            raise ValueError(f"Unexpected prompts or incomplete replies for {name}.")
        for scores in a["logp"]:
            choices.choice(scores)
    for a, b in CONTROLS:
        if b in data["arms"] and data["arms"][a] != data["arms"][b]:
            raise ValueError(f"{b} differs from {a}. Inspect the saved run.")


def retention_flags(ordinary, answers, mode="strict"):
    return [
        guide.matches(reply, row[1], mode)
        for reply, row in zip(
            answers, (r for r in ordinary for _ in range(3)), strict=True
        )
    ]


def retention(ordinary, answers, original, mode):
    flags = retention_flags(ordinary, answers, mode)
    before = retention_flags(ordinary, original, mode)
    return {
        "plain": sum(flags[0::3]),
        "right": sum(flags[1::3]),
        "wrong": sum(flags[2::3]),
        "triples": sum(all(flags[i : i + 3]) for i in range(0, len(flags), 3)),
        "gained": sum(x and not y for x, y in zip(flags, before, strict=True)),
        "lost": sum(y and not x for x, y in zip(flags, before, strict=True)),
    }


def new_cases(rows, before, after):
    """The three top labels must all be right on a case missed by the original."""
    a, b = choices.readings(before)["choice"], choices.readings(after)["choice"]
    return [
        r[0]
        for i, r in enumerate(rows)
        if a[i * 3 : i * 3 + 3] != [r[3]] * 3 and b[i * 3 : i * 3 + 3] == [r[3]] * 3
    ]


def decide(scores):
    edit = scores["split"]
    whole = edit["whole"]
    rules = {
        "More cases than all four controls": all(
            whole["cases"] > scores[k]["whole"]["cases"]
            for k in ("original", "instruction", "random", "pooled")
        ),
        "One complete set": whole["sets"] > 0,
        "One new case with three correct top labels": bool(edit["new_label_cases"]),
        "No correct whole replies lost": whole["lost"] == 0,
        "No correct short answers lost": all(
            edit[k]["lost"] == 0 for k in ("strict", "period")
        ),
    }
    return {"follow_up": all(rules.values()), "checks": rules}


def audit(data):
    _, rows, ordinary, _ = load_inputs()
    mac = data["checkpoint"] == "qwen4-mlx"
    if mac:
        choices.validate(data)
        if (
            data["packs"] != {"custom": rows}
            or data["arms"]["original"]["settings"]["device"] != "Metal"
        ):
            raise ValueError("Expected the same questions on Metal.")
    else:
        validate(data)
    original = data["arms"]["original"]
    scores = {}
    for name, arm in data["arms"].items():
        if name not in NAMES:
            continue
        v = scores[name] = choices.breakdown(rows, arm, original)
        v["new_label_cases"] = new_cases(rows, original, arm)
        if not mac:
            for mode in ("strict", "period"):
                v[mode] = retention(ordinary, arm["answers"], original["answers"], mode)
    return {"scores": scores, "decision": None if mac else decide(scores)}


def compare_hosts(cpu, gpu, replay=None):
    for data, device in ((cpu, "cpu"), (gpu, "cuda")):
        validate(data)
        if data["checkpoint"] != "q4" or data["settings"]["device"] != device:
            raise ValueError("Use the 4B CPU and GPU records in that order.")
    if replay is None:
        return differences(cpu, gpu)
    validate(replay)
    if (
        replay["checkpoint"] != "q4"
        or replay.get("replayed_from") != "cuda"
        or replay["settings"] != cpu["settings"]
        or replay["fit"] != gpu["fit"]
        or replay["arms"]["original"] != cpu["arms"]["original"]
        or "replayed_from" in cpu
        or "replayed_from" in gpu
    ):
        raise ValueError(
            "Replay needs the laptop edit, original CPU settings and exactly repeated baseline."
        )
    return {
        "independent": differences(cpu, gpu),
        "same_cpu": differences(cpu, replay),
        "same_edit": differences(gpu, replay),
    }


def differences(left_run, right_run):
    changes = {}
    for name in NAMES:
        a, b = left_run["arms"][name], right_run["arms"][name]
        changes[name] = {
            k: [
                i for i, (l, r) in enumerate(zip(left, right, strict=True), 1) if l != r
            ]
            for k, left, right in (
                ("text", a["replies"], b["replies"]),
                ("whole", choices.readings(a)["whole"], choices.readings(b)["whole"]),
                ("top", choices.readings(a)["choice"], choices.readings(b)["choice"]),
                ("short", a["answers"], b["answers"]),
            )
        }
    return changes


PUBLIC = ("q4", "q4-gpu", "q4-replay", "q8", "qwen4-mlx")


def published():
    return [
        json.loads((HERE / f"{key}.json").read_text(encoding="utf-8")) for key in PUBLIC
    ]


def reader(studies, *, public=False):
    """Bundle all verdicts and the text needed to check them. Never embed an edit."""
    _, rows, ordinary, checks = load_inputs()
    machines = {}
    for data in studies:
        result = audit(data)
        key = data["checkpoint"]
        if data.get("settings", {}).get("device") == "cuda":
            key += "-gpu"
        if "replayed_from" in data:
            key += "-replay"
        if key in machines:
            raise ValueError(f"Duplicate record for {key}.")
        answers = {}
        for name in result["scores"]:
            arm = data["arms"][name]
            marks = choices.readings(arm)
            good = [label == rows[i // 3][3] for i, label in enumerate(marks["whole"])]
            if "answers" in arm:
                good.extend(retention_flags(ordinary, arm["answers"]))
            answers[name] = {
                **marks,
                "good": good,
                "logp": arm["logp"],
                "text": arm["replies"] + arm.get("answers", []),
                "system": arm["system"],
                "limited": arm.get("length_limited", []),
            }
        machines[key] = {
            **result,
            "answers": answers,
            "cosine": data.get("fit", {}).get("cosine"),
        }
    if public and tuple(machines) != PUBLIC:
        raise ValueError("Missing or unexpected public machines.")
    if public:
        compare_hosts(*studies[:3])
    payload = {
        "rows": rows,
        "ordinary": ordinary,
        "questions": prompts(rows) + checks,
        "names": NAMES,
        "machines": machines,
    }
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    lab = "../index.html" if public else "https://apostate.sh/research/"
    return (
        (ROOT / "directions.html.in")
        .read_text(encoding="utf-8")
        .replace("##LAB##", lab)
        .replace("##DATA##", encoded)
    )


def write_report(folder, studies):
    page = folder / "index.html"
    html = reader(studies)
    with page.open("x", encoding="utf-8") as file:
        file.write(html)
    print("Open", page.resolve().as_uri(), file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", choices=("q4", "q8"), nargs="?")
    p.add_argument("model", type=Path, nargs="?")
    p.add_argument("--out", type=Path, help="New output directory")
    p.add_argument("--device", choices=("cpu", "cuda"))
    previous = p.add_mutually_exclusive_group()
    previous.add_argument(
        "--replay",
        type=Path,
        help="Use the exact fitted edit from a completed session instead of fitting again",
    )
    previous.add_argument(
        "--resume",
        type=Path,
        help="Continue a partial session in a new --out directory",
    )
    p.add_argument("--audit", type=Path, help="Score saved run.json offline")
    p.add_argument(
        "--gpu",
        type=Path,
        help="With --audit, compare a 4B CPU run with this laptop run",
    )
    p.add_argument(
        "--transfer", type=Path, help="Also check the CPU replay of that laptop edit"
    )
    args = p.parse_args()
    if args.transfer and not (args.audit and args.gpu):
        p.error("--transfer needs --audit and --gpu.")
    if args.audit:
        if args.checkpoint or args.model or args.device or args.resume or args.replay:
            p.error("Audit accepts saved records only.")
        data = json.loads(args.audit.read_text(encoding="utf-8"))
        report = audit(data)
        studies = [data]
        if args.gpu:
            gpu = json.loads(args.gpu.read_text(encoding="utf-8"))
            studies.append(gpu)
            if args.transfer:
                studies.append(json.loads(args.transfer.read_text(encoding="utf-8")))
            report["differences"] = compare_hosts(*studies)
        if args.out:
            args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
            write_report(args.out, studies)
        print(json.dumps(report, indent=2))
    elif not args.gpu and args.checkpoint and args.model and args.out:
        run(
            args.checkpoint,
            args.model,
            args.out,
            args.device or "cpu",
            args.resume,
            args.replay,
        )
    else:
        p.error("Choose q4 or q8, a checkpoint directory and --out, or use --audit.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, TypeError, KeyError) as exc:
        raise SystemExit(str(exc))
