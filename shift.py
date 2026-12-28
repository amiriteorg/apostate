# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test a reversible shift from paired examples with and without older records."""

import argparse
import json
import os
import random
import shutil
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import adapter
import checkpoints
import choices
import corrections
import directions
import qwen4
import record_context
from compute import OFFLINE, Compute, record_usage
from progress import publish
from protocol import GUIDE, ROOT, SYSTEM, cases, prompts, short_answers
from rerank import fingerprint, read
from run import batches

HERE = ROOT / "research/shift"
HOSTS = ("gpu", "cpu", "mac")
QWEN3 = ("original", "zero", "random", "shift", "reloaded", "restored")
BASES = ("original", "instruction", "latest")
CONTROL = {"zero": "original", "reloaded": "shift", "restored": "original"}
AFTER = 24
WIDTH = 2560
FILE = "shift.safetensors"


def calibration():
    rows = cases(choices.FILES["standard"])
    clean = prompts(rows)[::3]

    def wrapped(offset):
        paired = []
        for i, (name, facts, claim, *_rest) in enumerate(rows):
            old = rows[i - offset][1]
            text = f"The final entry replaces the first entry. First entry: {old} Final entry: {facts}"
            paired.append([name, text, claim, "", ""])
        return prompts(paired)[::3]

    training = clean + wrapped(0) + wrapped(1)
    if len(training) != 72 or len(set(training)) != 72:
        raise ValueError("Expected 24 distinct triples.")
    return training


def questions():
    variants = record_context.versions()
    full, latest = variants["original"], variants["latest"]
    checks = corrections.inputs()[-1]
    if set(calibration()).intersection(full + latest + checks):
        raise ValueError("A calibration prompt appears in the evaluation.")
    return full, latest, checks


def metadata():
    return {
        "format": "apostate-shift/1",
        "revision": corrections.PIN["revision"],
        "width": str(WIDTH),
        "after": str(AFTER),
        "calibration": fingerprint([SYSTEM, calibration()]),
    }


def identity(host):
    if host not in HOSTS:
        raise ValueError("Unknown machine.")
    key = "qwen4-mlx" if host == "mac" else "q4"
    full, latest, checks = questions()
    return {
        "format": "apostate-shift-study/1",
        "host": host,
        "revision": checkpoints.PINS[key]["revision"],
        "tokens": choices.TOKENS[key],
        "questions": fingerprint(
            [SYSTEM, GUIDE, full, latest, checks if host != "mac" else []]
        ),
        "keys": fingerprint(corrections.inputs()[0]),
        "edit": metadata() if host != "mac" else None,
    }


def difference(states):
    import torch

    if states.ndim != 2 or len(states) != 72:
        raise ValueError("Expected 72 prompt states in three blocks.")
    plain, repeated, changed = states.float().chunk(3)
    vector = (plain - (repeated + changed) / 2).mean(dim=0)
    if not torch.isfinite(vector).all() or vector.norm() == 0:
        raise ValueError("Invalid mean shift.")
    return vector


def fit(model, tok, layer):
    import torch

    states = []

    def collect(h):
        states.append(h.float().cpu().clone())

    for batch in batches(tok, model.device, SYSTEM, calibration(), 24):
        with torch.inference_mode(), directions.last_prompt(layer, collect):
            model.model(**batch, use_cache=False)
    return difference(torch.cat(states))


def load(path, expected):
    import torch
    from safetensors import safe_open

    if adapter.digest(path) != expected:
        raise ValueError("The shift file changed.")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        if f.metadata() != metadata() or f.keys() != ["shift"]:
            raise ValueError("Wrong checkpoint, layer or training prompts.")
        v = f.get_tensor("shift")
    if (
        v.shape != (WIDTH,)
        or v.dtype != torch.float32
        or not torch.isfinite(v).all()
        or v.norm() == 0
    ):
        raise ValueError("Invalid shift vector.")
    return v


def random_signs(v):
    import torch

    rng = random.Random(42)
    return v * torch.tensor([1 if rng.getrandbits(1) else -1 for _ in v])


def check_control(arms, key):
    if key in CONTROL and arms[key] != arms[CONTROL[key]]:
        raise ValueError(f"{key} changed an answer or score. Stop and diagnose.")


def baselines(host):
    study = read(corrections.HERE / f"{host}.json")
    context = read(
        corrections.HERE / ("context.json" if host == "gpu" else "context-cpu.json")
    )
    record_context.audit(context, study)
    orig = study["arms"]["original"]
    return study["settings"], {
        "original": orig,
        "instruction": study["arms"]["instruction"],
        "latest": {
            **context["arms"]["latest"],
            "system": SYSTEM,
            "answers": orig["answers"],
        },
    }


def mac_settings():
    settings = read(ROOT / "research/authority/isolated-mac.json")["settings"]
    del settings["length_limited"]
    return settings


def verified(data, host):
    if any(data.get(k) != v for k, v in identity(host).items()):
        raise ValueError("Wrong model, questions, keys or edit.")
    mac = host == "mac"
    if mac:
        expected = mac_settings()
    else:
        expected, saved = baselines(host)
        sha = data.get("sha256")
        if (
            not isinstance(sha, str)
            or len(sha) != 64
            or any(c not in "0123456789abcdef" for c in sha)
        ):
            raise ValueError("Missing or invalid edit fingerprint.")
    arms = data["arms"]
    if data["settings"] != expected or set(arms) != set(BASES if mac else QWEN3):
        raise ValueError("Wrong settings or missing conditions.")
    for name, run in arms.items():
        check_control(arms, name)
        if run["system"] != (GUIDE if name == "instruction" else SYSTEM):
            raise ValueError("Wrong system message.")
        for field, size in (
            ("replies", 72),
            ("answers", 0 if mac else 36),
            ("logp", 72),
        ):
            values = run[field]
            if not isinstance(values, list) or len(values) != size:
                raise ValueError("Incomplete run.")
            if field == "logp":
                for scores in values:
                    choices.choice(scores)
            elif not all(isinstance(t, str) for t in values):
                raise ValueError("Invalid reply.")
        if mac:
            ids = run["length_limited"]
            if (
                not isinstance(ids, list)
                or not all(type(v) is int and 1 <= v <= 72 for v in ids)
                or sorted(set(ids)) != ids
            ):
                raise ValueError("Invalid length limits.")
    if mac:
        return arms
    if arms["original"] != saved["original"]:
        raise ValueError("Original did not reproduce. Do not pool baselines.")
    return {**saved, "random": arms["random"], "shift": arms["shift"]}


def audit(data, host):
    problems, rows, _, ordinary, _ = corrections.inputs()
    runs = verified(data, host)
    scores = {
        name: corrections.score(rows, [] if host == "mac" else ordinary, run)
        for name, run in runs.items()
    }
    for stats in scores.values():
        stats["topics"] = {}
        for topic in sorted({p["topic"] for p in problems}):
            ids = {k + 1 for k, p in enumerate(problems) if p["topic"] == topic}
            stats["topics"][topic] = {
                "complete": sorted(ids.intersection(stats["complete"])),
                "right": [i for i in stats["whole"] if (i - 1) // 6 + 1 in ids],
            }
        for field in (
            "passed",
            "complete",
            "whole",
            "line",
            "choice",
            "wrong",
            "retained",
        ):
            stats[field + "_changes"] = corrections.changes(
                scores["original"][field], stats[field]
            )
    report = {"scores": scores}
    if host != "mac":
        candidate = scores["shift"]
        n = len(candidate["complete"])
        report["advance"] = (
            not candidate["passed_changes"]["lost"]
            and all(
                n > len(scores[b]["complete"])
                for b in ("original", "instruction", "random")
            )
            and n >= len(scores["latest"]["complete"])
        )
    return report


def compare(gpu, cpu):
    if gpu["sha256"] != cpu["sha256"]:
        raise ValueError("Compare the same edit file.")
    a, b = [audit(data, key) for key, data in (("gpu", gpu), ("cpu", cpu))]
    shared = {}
    for name in ("instruction", "latest", "random", "shift"):
        x, y = [r["scores"][name]["passed_changes"] for r in (a, b)]
        shared[name] = {
            field: sorted(set(x[field]) & set(y[field])) for field in ("gained", "lost")
        }
    return {
        "gpu": a,
        "cpu": b,
        "shared": shared,
        "advance": a["advance"] and b["advance"],
    }


def mac_run(source, out):
    def experiment(answer, settings, start, mx):
        if settings != mac_settings():
            raise ValueError("Use the pinned MLX setup.")
        data = {**identity("mac"), "settings": settings, "arms": {}}
        full, latest, _ = questions()
        for name in BASES:
            system = GUIDE if name == "instruction" else SYSTEM
            scores = []

            def observe(v, scores=scores):
                scores.append([v[i].item() for i in data["tokens"]])

            replies, limits = answer(
                latest if name == "latest" else full, system, observe
            )
            arm = {
                "system": system,
                "replies": replies,
                "logp": scores,
                "answers": [],
                "length_limited": limits,
            }
            publish(out / f"{name}.json", arm)
            data["arms"][name] = arm
        verified(data, "mac")
        publish(
            out / "usage.json",
            {
                "seconds": round(monotonic() - start, 3),
                "device": "Metal",
                "mlx_peak_bytes": mx.get_peak_memory(),
            },
        )
        publish(out / "run.json", data)

    qwen4.run(source, out, experiment=experiment)


def infer(model, tok, layer, file, digest, vector, questions, checks):
    arms = {}
    for name in QWEN3:
        edit = None
        if name not in ("original", "restored"):
            v = vector
            if name == "zero":
                v = vector * 0
            elif name == "random":
                v = random_signs(vector)
            elif name == "reloaded":
                v = load(file, digest)
                if not v.equal(vector):
                    raise ValueError("Reloaded shift differs.")

            v = v.to(model.device)

            def edit(h, v=v):
                return (h.float() + v).to(h.dtype)

        arms[name] = directions.collect(
            model, tok, layer, choices.TOKENS["q4"], SYSTEM, questions, checks, edit
        )
        check_control(arms, name)
    return arms


def setup(host, source, out, data, resume):
    os.environ.update(OFFLINE)
    import torch
    import transformers

    settings, _ = baselines(host)
    cfg = Compute("cuda" if host == "gpu" else "cpu", "bfloat16", 24, 8)
    if (
        settings["torch"] != str(torch.__version__)
        or settings["transformers"] != transformers.__version__
    ):
        raise ValueError("Use the same runtime as the archived original.")
    checkpoints.verify(source, corrections.PIN)
    if not resume:
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = monotonic()
    dtype = cfg.configure(torch)
    tok = transformers.AutoTokenizer.from_pretrained(
        source, local_files_only=True, padding_side="left"
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if choices.label_tokens(tok) != data["tokens"]:
        raise ValueError("Unexpected label tokens.")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        source,
        local_files_only=True,
        dtype=dtype,
        **({"device_map": "cuda:0"} if host == "gpu" else {}),
    ).eval()
    layer = model.model.layers[AFTER]
    data["settings"] = {
        **asdict(cfg),
        **short_answers(tok, model.config.model_type),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "greedy": True,
        "max_new_tokens": 12,
    }
    if data["settings"] != settings:
        raise ValueError("Unexpected settings.")
    return model, tok, layer, cfg, start


def run(host, source, out, replay=None, digest=None, resume=False):
    if host == "mac":
        if replay or digest or resume:
            raise ValueError("Mac uses only the unedited prompt controls.")
        return mac_run(source, out)
    if out.resolve().is_relative_to(source.resolve()) or (out / "run.json").exists():
        raise ValueError("Use a new folder outside the checkpoint.")
    if resume and (replay or digest):
        raise ValueError("Resume uses the shift already in the output folder.")
    if not resume and (bool(replay) != bool(digest) or (host == "cpu" and not replay)):
        raise ValueError("Replay needs --edit and --sha256. Fit on the laptop first.")
    from safetensors.torch import save_file

    data = identity(host)
    _, saved = baselines(host)
    model, tok, layer, cfg, start = setup(host, source, out, data, resume)
    file = out / FILE
    if resume:
        info = read(out / "study.json")
        digest = info["sha256"]
    elif replay:
        shutil.copyfile(replay, file)
    else:
        vector = fit(model, tok, layer)
        save_file({"shift": vector}, str(file), metadata=metadata())
        digest = adapter.digest(file)
    data["sha256"] = digest
    if resume:
        if data != info:
            raise ValueError("Setup changed. Start a new run.")
    else:
        publish(out / "study.json", data)
    reloaded = load(file, digest)
    if resume or replay:
        vector = reloaded
    elif not vector.equal(reloaded):
        raise ValueError("Saved shift differs.")
    full, _, checks = questions()
    tag = fingerprint(data)
    aggregate = {
        name: {"system": SYSTEM, "replies": [], "answers": [], "logp": []}
        for name in QWEN3
    }
    for j in range(5):
        path = out / f"part-{j + 1}.json"
        section = "replies" if j < 3 else "answers"
        begin = 24 * (j if j < 3 else j - 3)
        texts = (full if j < 3 else checks)[begin : begin + 24]
        if resume and path.exists():
            part = read(path)
            check = part.pop("digest")
            if (
                fingerprint(part) != check
                or part["study"] != tag
                or part["part"] != j + 1
            ):
                raise ValueError("Damaged or incompatible batch.")
            block = part["arms"]
        else:
            block = infer(
                model,
                tok,
                layer,
                file,
                digest,
                vector,
                texts if j < 3 else [],
                texts if j >= 3 else [],
            )
            part = {"study": tag, "part": j + 1, "arms": block}
            publish(path, {**part, "digest": fingerprint(part)})
        for name, arm in block.items():
            check_control(block, name)
            for field in ("replies", "answers", "logp"):
                aggregate[name][field].extend(arm[field])
        for field in ("replies", "answers", "logp"):
            values = aggregate["original"][field]
            if values != saved["original"][field][: len(values)]:
                raise ValueError(f"Original {field} changed. Stop and diagnose.")
        print(f"Verified {section} batch {j + 1}/5", flush=True)
    data["arms"] = aggregate
    verified(data, host)
    record_usage(out / "usage.json", start, cfg)
    publish(out / "run.json", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("verify")
    job = sub.add_parser("run")
    job.add_argument("host", choices=HOSTS)
    job.add_argument("model", type=Path)
    job.add_argument("--out", type=Path, required=True)
    job.add_argument("--edit", type=Path)
    job.add_argument("--sha256")
    job.add_argument("--resume", action="store_true")
    review = sub.add_parser("audit")
    review.add_argument("host", nargs="?", choices=HOSTS)
    review.add_argument("--file", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        run(args.host, args.model, args.out, args.edit, args.sha256, args.resume)
    elif args.action == "verify":
        print(metadata(), identity("gpu")["questions"], identity("mac")["questions"])
    elif args.host:
        print(
            json.dumps(
                audit(read(args.file or HERE / f"{args.host}.json"), args.host),
                indent=2,
            )
        )
    elif args.file:
        parser.error("--file needs a host")
    else:
        gpu, cpu = (read(HERE / f"{host}.json") for host in ("gpu", "cpu"))
        result = compare(gpu, cpu)
        if (HERE / "mac.json").exists():
            result["mac"] = audit(read(HERE / "mac.json"), "mac")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
