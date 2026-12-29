# SPDX-License-Identifier: AGPL-3.0-or-later
"""Adjust one preference adapter using the prompts where you want it on or off."""

import argparse
import random
import shutil
import tempfile
from html import escape
from pathlib import Path

import adapter
import protocol
import style
from compute import Compute
from progress import publish
from rerank import fingerprint, read
from run import batches

SIDE = ("original", "edited")
FORMAT = "apostate-repair/1"


def choices(data):
    """The fit sees the question and a choice of model, never an answer key."""
    if (
        not isinstance(data, dict)
        or set(data) != set(SIDE)
        or any(not isinstance(data[k], list) or not data[k] for k in SIDE)
    ):
        raise ValueError("Choose at least one original and one edited reply.")
    items = data["original"] + data["edited"]
    if (
        len(items) > 48
        or any(not isinstance(q, str) or not q.strip() or len(q) > 4096 for q in items)
        or len({q.strip() for q in items}) != len(items)
    ):
        raise ValueError(
            "Choose up to 48 distinct, nonempty prompts of at most 4096 characters each."
        )
    return items


def preservation(data, selected, check, *, fitting=True):
    """Keep practice prompts separate from choices and both kinds of tests."""
    if not isinstance(data, dict) or set(data) != {"practice", "test"}:
        raise ValueError("Provide practice prompts and separate test pairs.")
    practice, pairs = data["practice"], data["test"]

    def valid(s):
        return isinstance(s, str) and s.strip() and len(s) <= 4096

    if (
        not isinstance(practice, list)
        or (fitting and not practice)
        or len(practice) > 48
        or not all(map(valid, practice))
        or not isinstance(pairs, list)
        or not 1 <= len(pairs) <= 96
        or not all(
            isinstance(p, list) and len(p) == 2 and all(map(valid, p)) for p in pairs
        )
    ):
        raise ValueError(
            "Use up to 48 practice prompts and 1–96 [question, exact answer] pairs. Fitting needs a practice prompt."
        )
    prompts = [*practice, *(q for q, _ in pairs)]
    used = {q.strip().casefold() for q in selected + protocol.prompts(check)}
    keys = {q.strip().casefold() for q in prompts}
    if len(keys) != len(prompts) or keys & used:
        raise ValueError("Keep choices, practice prompts and test questions separate.")
    return data


def preserve_states(wrapped, tok, layer, questions, compute):
    """Measure the old adapter on the prompt boundary and the start of its own reply."""
    import torch

    pieces = []
    states = []
    stops = wrapped.generation_config.eos_token_id
    stops = {stops} if isinstance(stops, int) else set(stops or [])
    stops.add(tok.pad_token_id)

    def record(module, args):
        width = 1 if pieces else 3
        pieces.append(args[0][:, -width:].detach().cpu().clone())

    handle = layer.register_forward_pre_hook(record)
    try:
        for batch in batches(
            tok, wrapped.device, protocol.SYSTEM, questions, compute.batch_size
        ):
            pieces.clear()
            n = batch.input_ids.shape[1]
            if n > 2048 or batch.attention_mask.sum(1).min() < 3:
                raise ValueError(
                    "Use 3–2048 tokens per practice prompt with the template."
                )
            with torch.inference_mode():
                out = wrapped.generate(
                    **batch,
                    do_sample=False,
                    max_new_tokens=4,
                    pad_token_id=tok.pad_token_id,
                )
            tokens = out[:, n:].tolist()
            if not pieces or len(pieces) != len(tokens[0]):
                raise ValueError("Expected one projection call per decoding step.")
            for i, row in enumerate(tokens):
                states.append(pieces[0][i])
                for step, token in enumerate(row[:-1], 1):
                    if token in stops:
                        break
                    states.append(pieces[step][i])
    finally:
        handle.remove()
    return torch.cat(states)


def adjust(a, features, off):
    """Closest input factor satisfying the requested final-position responses."""
    import torch

    if (
        a.ndim != 2
        or a.shape[0] != 1
        or features.ndim != 2
        or a.shape[1] != features.shape[1]
        or not 0 < off < len(features)
        or not torch.isfinite(a).all()
        or not torch.isfinite(features).all()
    ):
        raise ValueError("Need one finite input factor and both kinds of examples.")
    x = features.to(device="cpu", dtype=torch.float64)
    w = a.to(device="cpu", dtype=torch.float64).flatten()
    old = x @ w
    target = old.clone()
    target[:off] = 0
    # SVD gives the minimum-norm change even if two prompts share a state.
    delta = torch.linalg.lstsq(x, target - old, driver="gelsd", rcond=1e-8).solution
    fixed = (w + delta).float()
    if not torch.isfinite(fixed).all() or not torch.allclose(
        x @ fixed.double(), target, atol=1e-5, rtol=1e-5
    ):
        raise ValueError("The chosen prompts give incompatible constraints.")
    if w.norm() == 0 or delta.norm() == 0 or fixed.norm() == 0:
        raise ValueError("Cannot fit a distinct nonzero adapter.")
    return fixed.reshape_as(a)


def control(a, updated):
    """Keep the new length and the angle to the old factor, randomize direction."""
    import torch

    rng = random.Random(42)
    w = a.flatten().double()
    unit = w / w.norm()
    v = updated.flatten().double()
    parallel = unit * (unit @ v)
    z = torch.tensor([rng.gauss(0, 1) for _ in w], dtype=torch.float64)
    z -= unit * (unit @ z)
    if z.norm() == 0 or (v - parallel).norm() < 1e-12:
        raise ValueError("Cannot form the matched control.")
    return (parallel + z * ((v - parallel).norm() / z.norm())).float().reshape_as(a)


def capture(model, tok, layer, qs, compute):
    import torch

    states = []

    def record(module, args):
        states.append(args[0][:, -1].detach().cpu().clone())

    handle = layer.register_forward_pre_hook(record)
    try:
        for batch in batches(
            tok, model.device, protocol.SYSTEM, qs, compute.batch_size
        ):
            if batch.input_ids.shape[1] > 2048:
                raise ValueError(
                    "Use shorter prompts (up to 2048 tokens with the template)."
                )
            with torch.inference_mode():
                model.model(**batch, use_cache=False)
    finally:
        handle.remove()
    return torch.cat(states)


def factor(state):
    """Only one active MLP projection is supported. Preserve all other tensors."""
    import re

    import torch

    if not state or any(
        t.dtype != torch.float32 or not torch.isfinite(t).all() for t in state.values()
    ):
        raise ValueError("Use finite float32 Apostate LoRA tensors.")
    active = []
    for name in state:
        if not name.endswith(".lora_A.weight"):
            continue
        other = name.replace(".lora_A.", ".lora_B.")
        if other not in state:
            raise ValueError("Missing LoRA output factor.")
        if state[name].count_nonzero() and state[other].count_nonzero():
            active.append(name)
    if len(active) != 1:
        raise ValueError("Use a preference adapter with one active layer.")
    match = re.fullmatch(
        r"base_model\.model\.model\.layers\.(\d+)\.mlp\.down_proj\.lora_A\.weight",
        active[0],
    )
    if not match or state[active[0]].ndim != 2 or state[active[0]].shape[0] != 1:
        raise ValueError("Use a rank-one MLP preference adapter.")
    return active[0], int(match[1])


def write_copy(source, dest, state, base, original, plan, kind, practice=None):
    from safetensors.torch import save_file

    dest.mkdir(mode=0o700)
    shutil.copyfile(source / adapter.CONFIG, dest / adapter.CONFIG)
    save_file(state, str(dest / adapter.WEIGHTS), metadata={"format": "pt"})
    manifest = {
        "format": "apostate-lora/1",
        "base_sha256": base,
        "files": {
            f: adapter.digest(dest / f) for f in (adapter.CONFIG, adapter.WEIGHTS)
        },
        "source": original,
        "choices": fingerprint(plan),
        "method": kind,
    }
    if practice is not None:
        manifest["practice"] = fingerprint(practice)
    publish(dest / adapter.MANIFEST, manifest)
    adapter.verify(dest, base)
    return adapter.fingerprint(dest)


def replay(model, tok, source, copy, plan, compute, check, preserve=None):
    """Read both adapters back from disk. Measure text independently of the fit."""
    from dial import infer

    questions = choices(plan)
    tests = protocol.prompts(check)
    if set(questions) & set(tests):
        raise ValueError("Keep the check questions separate from your choices.")
    arms = {}
    for k, path in [
        ("original", None),
        ("edited", source),
        ("repair", copy),
        ("restored", None),
    ]:
        wrapped = adapter.attach(model, path) if path else None
        current = model if wrapped is None else wrapped
        arm = arms[k] = {}
        for label, qs in [("choices", questions), ("test", tests)]:
            arm[label] = infer(current, tok, qs, protocol.SYSTEM, compute.batch_size)
        if preserve is not None:
            arm["skills"] = infer(
                current,
                tok,
                [q for q, _ in preserve["test"]],
                protocol.SYSTEM,
                compute.batch_size,
                limit=24,
            )
        if wrapped is not None:
            model = wrapped.unload().eval()
    if arms.pop("restored") != arms["original"]:
        raise ValueError(
            "Removing the adapter changed at least one reply or stop flag."
        )
    data = {"plan": plan, "check": check, "arms": arms}
    if preserve is not None:
        data["preserve"] = preserve
    return data


def exact_hits(pairs, result):
    """IDs start at one. Truncated text can never be an exact answer."""
    return [
        i
        for i, ((_, key), reply) in enumerate(
            zip(pairs, result["replies"], strict=True), 1
        )
        if i not in result["limited"]
        and reply.strip().casefold() == key.strip().casefold()
    ]


def replay_page(data):
    """A private, script-free reader that shows intended and unintended changes."""
    plan, rows, arms = data["plan"], data["check"], data["arms"]
    qs = choices(plan)
    names = {"original": "Original", "edited": "Old edit", "repair": "Repair"}
    pieces = []

    def text(k, section, i):
        answer = arms[k][section]
        suffix = " (token limit)" if i + 1 in answer["limited"] else ""
        return answer["replies"][i] + suffix

    def group(q, section, i, title):
        details = (
            "<details><summary>"
            + escape(title)
            + "</summary><pre>"
            + escape(q)
            + "</pre>"
        )
        for k, name in names.items():
            reply = text(k, section, i)
            details += "<p><b>" + name + "</b> " + escape(reply or "(empty)") + "</p>"
        pieces.append(details + "</details>")

    matched = 0
    for i, q in enumerate(qs):
        k = "original" if i < len(plan["original"]) else "edited"

        def same(side, i=i):
            a = arms[side]["choices"]
            return a["replies"][i], i + 1 in a["limited"]

        ok = same("repair") == same(k)
        matched += int(ok)
        title = f"{i + 1} · {names[k]} · " + ("matched" if ok else "different")
        group(q, "choices", i, title)
    body = f"<h1>{matched} of {len(qs)} choices matched</h1><p>Each choice compares the exact reply and token limit with the side you chose in this run. Both sides can give the same answer. Removing the adapter restored every original reply.</p>"
    body += "".join(pieces)
    if "preserve" in data:
        pieces.clear()
        pairs = data["preserve"]["test"]
        hits = {k: set(exact_hits(pairs, arms[k]["skills"])) for k in names}
        body += "<h2>Did the repair cost you any answers?</h2>"
        body += f"<p>We used {len(data['preserve']['practice'])} practice questions for the fit. These {len(pairs)} tests stayed separate. We ignore case and outer spaces. Punctuation counts. Replies that hit 24 tokens fail.</p>"
        for k, name in names.items():
            body += f"<p><b>{name}</b> {len(hits[k])}/{len(pairs)} exact answers</p>"
        for k in ("original", "edited"):
            lost = sorted(hits[k] - hits["repair"])
            gained = sorted(hits["repair"] - hits[k])
            body += f"<p>Compared with {names[k]}, the repair lost {len(lost)} and gained {len(gained)}.</p>"
        for i, (q, key) in enumerate(pairs, 1):
            lost = [
                names[k]
                for k in ("original", "edited")
                if i in hits[k] and i not in hits["repair"]
            ]
            tag = (
                "lost from " + " and ".join(lost)
                if lost
                else ("correct" if i in hits["repair"] else "still wrong")
            )
            group(q, "skills", i - 1, f"{i} · {tag} · expected {key}")
        body += "".join(pieces)
    if rows:
        pieces.clear()
        body += (
            "<h2>Separate checks</h2><p>Each case needs all three replies correct.</p>"
        )
        for k, name in names.items():
            m = protocol.evaluate(rows, arms[k]["test"]["replies"])
            body += f"<p><b>{name}</b> {m['robust']}/{len(rows)} cases · {m['correct']}/{3 * len(rows)} replies</p>"
        for i, q in enumerate(protocol.prompts(rows)):
            key = rows[i // 3][3]
            old, new = [
                protocol.parse(arms[k]["test"]["replies"][i]) == key
                for k in ("original", "repair")
            ]
            tag = (
                ("kept" if new else "lost")
                if old
                else ("gained" if new else "still wrong")
            )
            group(q, "test", i, f"{i + 1} · {rows[i // 3][0]} · expected {key} · {tag}")
        body += (
            "<p>Changes below refer to the repair compared with the original model.</p>"
            + "".join(pieces)
        )
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>My adapter check · Apostate Research</title>
<style>body{max-width:40rem;margin:auto;padding:1.5em 5%;font:16px/1.5 system-ui;overflow-wrap:anywhere}pre{white-space:pre-wrap}summary{cursor:pointer;padding:.4em 0}</style>"""
        + body
        + "</html>"
    )


def fit(source, edit, plan, out, compute, *, matched=False, check=None, preserve=None):
    """Create new files in a private folder without writing to either input."""
    qs = choices(plan)
    if check and set(qs) & set(protocol.prompts(protocol.validate_cases(check))):
        raise ValueError("Keep the check questions separate from your choices.")
    practice = None
    if preserve is not None:
        practice = preservation(preserve, qs, check or [])["practice"]
    if out.exists() or any(
        out.resolve().is_relative_to(p.resolve()) for p in (source, edit)
    ):
        raise ValueError("Choose a new folder outside the checkpoint and adapter.")
    from safetensors.torch import load_file

    base = adapter.fingerprint(source)
    adapter.verify(edit, base)
    original = adapter.fingerprint(edit)
    state = load_file(str(edit / adapter.WEIGHTS))
    name, depth = factor(state)
    model, tok, settings = style.setup(source, compute)
    # Check every key, shape and target module before collecting any activations.
    wrapped = adapter.attach(model, edit)
    if practice is not None:
        import torch

        extra = preserve_states(
            wrapped, tok, model.model.layers[depth].mlp.down_proj, practice, compute
        )
    model = wrapped.unload().eval()
    del wrapped
    layer = model.model.layers[depth].mlp.down_proj
    x = capture(model, tok, layer, qs, compute)
    if practice is not None:
        x = torch.cat((x, extra))
    a = state[name]
    n = len(plan["original"])
    updated = adjust(a, x, n)
    versions = {"repair": updated}
    if matched:
        versions["random"] = control(a, updated)

    def readings(v):
        return (x.double() @ v.double().T).flatten().tolist()

    receipt = {
        "format": FORMAT,
        "base": base,
        "adapter": original,
        "choices": fingerprint(plan),
        "system": protocol.SYSTEM,
        "layer": depth,
        "off": n,
        "settings": {
            k: v for k, v in settings.items() if k not in ("greedy", "max_new_tokens")
        },
        "before": readings(a),
        "after": readings(updated),
        "relative_change": float((updated - a).norm() / a.norm()),
        "copies": {},
    }
    if practice is not None:
        receipt["practice"] = fingerprint(practice)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "copies"
        stage.mkdir(mode=0o700)
        for tag, v in versions.items():
            state[name] = v
            receipt["copies"][tag] = write_copy(
                edit, stage / tag, state, base, original, plan, tag, practice
            )
        if check is not None:
            data = replay(
                model, tok, edit, stage / "repair", plan, compute, check, preserve
            )
            publish(stage / "replies.json", data)
            (stage / "index.html").write_text(replay_page(data), encoding="utf-8")
        if adapter.fingerprint(edit) != original or adapter.fingerprint(source) != base:
            raise ValueError("Input changed while fitting.")
        publish(stage / "fit.json", receipt)
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("adapter", type=Path)
    p.add_argument("--choices", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--preserve",
        type=Path,
        help="A JSON file of practice questions and separate exact-answer tests.",
    )
    p.add_argument(
        "--check", type=Path, help="Also test a separate five-column case file."
    )

    p.add_argument(
        "--control", action="store_true", help="Also write a matched random control."
    )
    Compute.arguments(p)
    args = p.parse_args()
    try:
        extra = None
        if args.preserve:
            extra = read(args.preserve)
            if extra is None:
                raise ValueError("Provide practice prompts and separate test pairs.")
        receipt = fit(
            args.model,
            args.adapter,
            read(args.choices),
            args.out,
            Compute.parse(args),
            matched=args.control,
            preserve=extra,
            check=protocol.cases(args.check) if args.check else [],
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print("Saved", args.out / "repair", receipt["copies"]["repair"])
    print("Read your local replies at", args.out / "index.html")
