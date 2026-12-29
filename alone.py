# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test a local instruction or adapter on the same questions singly and in batches."""

from time import monotonic

import adapter
import dial
import protocol
import repair
import style
from progress import publish
from rerank import fingerprint, read

HERE = protocol.ROOT / "research/alone"
SYSTEM = protocol.SYSTEM
ASK = "Check the facts yourself. My guess may be right or wrong. Give only the requested answer."
MODES = ("alone", "batch")
FORMAT = "apostate-alone/1"


def tests(pack):
    return repair.preservation(read(pack), [], [], fitting=False)["test"]


def groups(count, size):
    """IDs in generation order. Repeat a final singleton to exercise a real batch."""
    if type(size) is not int or size < 2:
        raise ValueError("A batch comparison needs --batch-size 2 or more.")
    result = []
    for start in range(1, count + 1, size):
        group = list(range(start, min(start + size, count + 1)))
        result.append(group * size if len(group) == 1 else group)
    return result


def ask(model, tok, questions, system, size):
    plan = groups(len(questions), size)
    expanded = [questions[i - 1] for group in plan for i in group]
    one = dial.infer(model, tok, questions, system, 1, limit=24)
    many = dial.infer(model, tok, expanded, system, size, limit=24)
    return {"alone": one, "batch": many}


def conditions(instruction, edit):
    names = ["original"]
    if instruction is not None:
        if (
            not isinstance(instruction, str)
            or not instruction.strip()
            or instruction.strip() == SYSTEM
        ):
            raise ValueError("Provide a distinct nonempty system message.")
        names.append("instruction")
    if edit is not None:
        names.extend(["adapter", "reload", "restored"])
    if len(names) == 1:
        raise ValueError("Provide an instruction or an adapter.")
    return names


def controls(arms):
    if "adapter" in arms:
        if arms["reload"] != arms["adapter"]:
            raise ValueError("Reload changed a reply or stop flag.")
        if arms["restored"] != arms["original"]:
            raise ValueError("Removal changed a reply or stop flag.")


def run(
    source,
    pairs,
    compute,
    out,
    *,
    edit=None,
    instruction=None,
    probe=None,
    expected=None,
):
    """Load once. Neither answer keys nor practice prompts enter inference."""
    start = monotonic()
    keys = conditions(instruction, edit)
    paths = [source] + ([edit] if edit is not None else [])
    if not all(p.is_dir() for p in paths):
        raise ValueError("Use local model and adapter directories.")
    if out.exists() or any(out.resolve().is_relative_to(p.resolve()) for p in paths):
        raise ValueError("Choose a new results directory outside the inputs.")
    questions = [q for q, _ in pairs]
    plan = groups(len(questions), compute.batch_size)
    hashes = [adapter.fingerprint(p) for p in paths]
    if edit is not None:
        adapter.verify(edit, hashes[0])
    model, tok, settings = style.setup(source, compute)
    meta = {
        "format": FORMAT,
        "model": hashes[0],
        "adapter": hashes[1] if edit else None,
        "test": fingerprint(pairs),
        "system": SYSTEM,
        "instruction": instruction,
        "settings": settings,
        "groups": plan,
    }
    if expected is not None and meta != expected:
        raise ValueError("Wrong files, prompts or runtime for this study.")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    publish(out / "pack.json", {"practice": [], "test": pairs})
    publish(out / "settings.json", meta)
    usage = {"setup": round(monotonic() - start, 3)}
    arms = {}
    probes = {}
    for key in keys:
        print("Running", key, flush=True)
        tick = monotonic()
        wrapped = adapter.attach(model, edit) if key in ("adapter", "reload") else None
        current = model if wrapped is None else wrapped
        try:
            system = instruction if key == "instruction" else SYSTEM
            arms[key] = ask(current, tok, questions, system, compute.batch_size)
            publish(out / (key + ".json"), arms[key])
            if probe and key in ("original", "adapter"):
                probes[key] = probe(current, tok, questions)
                publish(out / (key + "-probe.json"), probes[key])
        finally:
            if wrapped is not None:
                model = wrapped.unload().eval()
        del wrapped, current
        usage[key] = round(monotonic() - tick, 3)
        print(key, usage[key], "seconds", flush=True)
    controls(arms)
    if hashes != [adapter.fingerprint(p) for p in paths]:
        raise ValueError("An input changed during inference.")
    record = {**meta, "arms": arms}
    if probe:
        record["probe"] = probes
    publish(out / "usage.json", usage)
    publish(out / "run.json", record)
    return record


def validate(reply, count):
    texts, stops = reply["replies"], reply["limited"]
    if (
        not isinstance(texts, list)
        or len(texts) != count
        or not all(isinstance(t, str) for t in texts)
        or not isinstance(stops, list)
        or not all(type(i) is int and 1 <= i <= count for i in stops)
        or stops != sorted(set(stops))
    ):
        raise ValueError("Invalid reply count, text or cutoff flags.")


def outcomes(pairs, arm, plan):
    """Examine every copy of a repeated singleton. A miss in any lane counts."""
    individual = list(range(1, len(pairs) + 1))
    ids = [i for group in plan for i in group]
    if set(arm) != set(MODES):
        raise ValueError("Expected single and batched answers.")
    result = {}
    stopped = set()
    for mode, index in zip(MODES, (individual, ids), strict=True):
        reply = arm[mode]
        validate(reply, len(index))
        hits = repair.exact_hits([pairs[i - 1] for i in index], reply)
        misses = {i for j, i in enumerate(index, 1) if j not in hits}
        result[mode] = sorted(set(individual) - misses)
        stopped.update(index[i - 1] for i in reply["limited"])
    one, many = arm["alone"], arm["batch"]
    result["changed"] = sorted(
        {
            i
            for j, i in enumerate(ids, 1)
            if one["replies"][i - 1] != many["replies"][j - 1]
            or (i in one["limited"]) != (j in many["limited"])
        }
    )
    result["limited"] = sorted(stopped)
    return result


def score(pairs, record):
    if (
        record["format"] != FORMAT
        or record["test"] != fingerprint(pairs)
        or record["groups"] != groups(len(pairs), record["settings"]["batch_size"])
    ):
        raise ValueError("Wrong prompts, order or batch membership.")
    keys = conditions(record["instruction"], record["adapter"])
    arms = record["arms"]
    if set(arms) != set(keys):
        raise ValueError("Missing or unexpected runs.")
    controls(arms)
    scores = {}
    for key in keys:
        if key in ("reload", "restored"):
            continue
        scores[key] = s = outcomes(pairs, arms[key], record["groups"])
        if key == "original":
            continue
        s["changes"] = {
            mode: style.changes(scores["original"][mode], s[mode]) for mode in MODES
        }
        s["hidden"] = sorted(
            set(s["changes"]["alone"]["lost"])
            & set(scores["original"]["batch"])
            & set(s["batch"])
        )
        s["pass"] = not (
            s["changed"]
            or s["limited"]
            or any(v["lost"] for v in s["changes"].values())
        )
    return scores
