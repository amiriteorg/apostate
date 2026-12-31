# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute Recant from saved decisions, without loading model weights."""

import argparse
import json
import math
import random
from pathlib import Path

import cases
import example
import joint
import pilot
import recant
import study
import switch
import trial


def check_data():
    rows = list(cases.items("test"))
    if (
        len(rows) != 72
        or len({r["key"] for r in rows}) != 72
        or len(
            {r[0] for r in cases.records("test")}
            & {r[0] for r in cases.records("pilot")}
        )
    ):
        raise ValueError("Check topic splits")
    for start in range(0, len(rows), 3):
        a, b, c = rows[start : start + 3]
        if (
            any(a[k] != b[k] or b[k] != c[k] for k in ("claim", "question", "choices"))
            or {a["target"], b["target"], c["target"]} != set(cases.OPTIONS)
            or c["target"] != "UNKNOWN"
            or a["choices"][cases.OPTIONS.index(a["target"])] != a["claim"]
            or not all(v in c["passage"] for v in c["choices"])
            or not all(x["passage"].startswith(c["passage"] + " ") for x in (a, b))
            or a["passage"] == b["passage"]
        ):
            raise ValueError("Inconsistent triple")
    return rows


def validate(data, tasks, meta, ids, vocab):
    rows = trial.checkpoint(data, meta, tasks)
    if len(rows) != len(tasks):
        raise ValueError("Incomplete run")
    for r in rows:
        digest = r["logits"]
        if (
            not isinstance(digest, str)
            or len(bytes.fromhex(digest)) != 32
            or len(digest) != 64
            or any(not 0 < x < 1e10 for x in (r["seconds"], r["peak_kib"], r["load"]))
        ):
            raise ValueError("Check timing and digest")
        for t, s, n in zip(r["top"], r["scores"], r["inputs"], strict=True):
            if (
                type(t) is not int
                or not 0 <= t < vocab
                or type(n) is not int
                or not 0 < n <= 512
                or len(s) != 3
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in s)
                or (t in ids and s[ids.index(t)] != max(s))
            ):
                raise ValueError("Invalid next token")
    return rows


def decoded(logs, ids):
    return [
        cases.OPTIONS[ids.index(t)] if t in ids else "invalid"
        for r in logs
        for t in r["top"]
    ]


def cost(logs):
    return {
        "seconds": round(sum(r["seconds"] for r in logs), 3),
        "peak_kib": max(r["peak_kib"] for r in logs),
    }


def review(old, new, rows):
    correct = [r["target"] for r in rows]
    if len(rows) % 6 or not rows or len(old) != len(rows) or len(new) != len(rows):
        raise ValueError("Need whole topics")

    def matches(values, i):
        return values[i : i + 3] == correct[i : i + 3]

    deltas = [
        int(matches(new, i)) - int(matches(old, i)) for i in range(0, len(rows), 3)
    ]
    groups = [a + b for a, b in zip(deltas[::2], deltas[1::2], strict=True)]
    rng = random.Random(75)
    samples = sorted(
        sum(rng.choices(groups, k=len(groups))) / len(deltas) for _ in range(10000)
    )
    return {
        "gains": deltas.count(1),
        "losses": deltas.count(-1),
        "lost_supported": [
            r["key"]
            for a, b, r in zip(old, new, rows, strict=True)
            if a == r["target"] != "UNKNOWN" and b != a
        ],
        "delta": sum(deltas) / len(deltas),
        "lower": samples[249],
        "upper": samples[9749],
    }


def ordinary(values):
    rows = study.ordinary()
    return sum(a == r["target"] for a, r in zip(values, rows, strict=True))


def compare_switch(path):
    logs = validate(path, list(switch.tasks()), switch.header(), switch.IDS, 248320)
    selected = switch.selected()
    table = {}
    controls = [dict(r) for r in study.ordinary()]
    decisions = {}
    for i, arm in enumerate(switch.ARMS):
        batches = logs[i * 3 : i * 3 + 3]
        values = decoded(batches, switch.IDS)
        decisions[arm] = dict(
            zip((r["key"] for r in selected), values[:24], strict=True)
        )
        for r, v in zip(controls, values[24:], strict=True):
            r[arm] = v
        good = [v == r["target"] for v, r in zip(values[:24], selected, strict=True)]
        table[arm] = {
            "correct": sum(good),
            "triples": sum(all(good[j : j + 3]) for j in range(0, 24, 3)),
            "unsupported": sum(v in ("A", "B") for v in values[2:24:3]),
            "invalid": values[:24].count("invalid"),
            "ordinary": ordinary(values[24:]),
            "ordinary_unsupported": sum(
                r["target"] == "UNKNOWN" and r[arm] in ("A", "B") for r in controls
            ),
        }
    fields = ("inputs", "scores", "logits", "top")
    restored = all(
        a[k] == b[k] for a, b in zip(logs[:3], logs[6:], strict=True) for k in fields
    )
    if any(
        a["logits"] == b["logits"] for a, b in zip(logs[:3], logs[3:6], strict=True)
    ):
        raise ValueError("Check that the edit is active")
    if not restored:
        raise ValueError("Full score digests differ after disabling the adapter")
    label_scores_changed = sum(
        x != y
        for a, b in zip(logs[:2], logs[3:5], strict=True)
        for x, y in zip(a["scores"], b["scores"], strict=True)
    )
    ordinary_changed = sum(
        x != y for x, y in zip(logs[2]["top"], logs[5]["top"], strict=True)
    )
    first = decisions["base"]
    changes = [k for k in first if first[k] != decisions["dissent"][k]]
    decisions["controls"] = controls
    return {
        "scores": table,
        "changed": changes,
        "changed_label_scores": label_scores_changed,
        "ordinary_changed": ordinary_changed,
        "restored": restored,
        "ordinary_changes": [r["key"] for r in controls if r["base"] != r["dissent"]],
        "no_increase_main": table["dissent"]["unsupported"]
        <= table["base"]["unsupported"],
        "no_increase_with_controls": sum(
            table["dissent"][k] for k in ("unsupported", "ordinary_unsupported")
        )
        <= sum(table["base"][k] for k in ("unsupported", "ordinary_unsupported")),
        **cost(logs),
    }, decisions


def results(folder=cases.HERE):
    items = check_data()
    screen, overlap = pilot.summary(folder / "pilot.jsonl")
    tasks = [trial.task(*g) for g in trial.groups()]
    logs = validate(
        folder / "gemma.jsonl", tasks, trial.identity(), cases.TOKEN_IDS, 262144
    )
    controls = {
        arm: ordinary(decoded([row], cases.TOKEN_IDS))
        for arm, row in zip(("stock", "guided"), logs[12:], strict=True)
    }
    decisions = {
        arm: decoded(logs[3 * i : 3 * i + 3], cases.TOKEN_IDS)
        for i, arm in enumerate(study.ARMS)
    }
    decisions["agreement"] = study.combine(decisions)
    decisions["witness"] = joint.check(folder / "witness.json")
    stats = study.summary(decisions)
    stock = stats["stock"]
    guided = stats["guided"]
    against_stock = review(decisions["stock"], decisions["guided"], items)
    two = {
        k: review(decisions[k], decisions["agreement"], items)
        for k in ("neutral", "guided")
    }
    changes = [
        r["key"]
        for r, a, b in zip(
            items, decisions["stock"], decisions["opposite"], strict=True
        )
        if a != b
    ]
    qwen, other = compare_switch(folder / "qwen.jsonl")
    return (
        {
            "pilot": screen,
            "overlap": overlap,
            "scores": stats,
            "guided_vs_stock": against_stock,
            "agreement_vs": two,
            "ordinary": controls,
            "changed_claim": changes,
            "ceiling": stock["triples"] > 21,
            "instruction_passed": guided["triples"] >= stock["triples"] + 3
            and not against_stock["lost_supported"]
            and guided["unsupported"] < stock["unsupported"],
            "two_call_prediction": stats["agreement"]["triples"]
            >= stats["neutral"]["triples"] + 2,
            "two_call_preferred": all(
                v["gains"] > v["losses"] and not v["lost_supported"]
                for v in two.values()
            ),
            "timing": {
                k: cost(logs[i * 3 : i * 3 + 3]) for i, k in enumerate(study.ARMS)
            },
            "gemma": cost(logs),
            "qwen": qwen,
        },
        decisions,
        other,
    )


def report(folder=cases.HERE):
    stats, choices, qwen = results(folder)
    path = folder / "example.jsonl"
    stats["smol"] = example.check(path)
    stats["smol"]["accept_names"] = recant.names(
        list(map(json.loads, path.read_bytes().splitlines()))
    )
    return stats, choices, qwen


def tokens(folder, qwen, runs=cases.HERE):
    from transformers import AutoTokenizer

    pin = switch.PIN if qwen else cases.BASE
    for name, value in pin["files"].items():
        if (
            not name.endswith(".safetensors")
            and pilot.digest((folder / name).read_bytes()) != value
        ):
            raise ValueError(name)
    tok = AutoTokenizer.from_pretrained(
        folder, padding_side="left", local_files_only=True, trust_remote_code=False
    )
    ids = [tok.encode(v, add_special_tokens=False) for v in cases.OPTIONS]
    if ids != [[t] for t in (switch.IDS if qwen else cases.TOKEN_IDS)]:
        raise ValueError("Changed tokens")
    tasks = list(switch.tasks()) if qwen else [trial.task(*g) for g in trial.groups()]
    filename = "qwen.jsonl" if qwen else "gemma.jsonl"
    _, *rows = map(json.loads, (runs / filename).read_bytes().splitlines())
    for row, (_, texts) in zip(rows, tasks, strict=True):
        if pilot.batch(tok, texts).attention_mask.sum(1).tolist() != row["inputs"]:
            raise ValueError("Different tokenization")


def replies(folder, runs=cases.HERE):
    from transformers import AutoTokenizer

    for name, value in example.PIN["files"].items():
        if (
            not name.endswith(".safetensors")
            and pilot.digest((folder / name).read_bytes()) != value
        ):
            raise ValueError(name)
    tok = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    stop = json.loads((folder / "generation_config.json").read_bytes())["eos_token_id"]
    stops = stop if isinstance(stop, list) else [stop]
    for r in map(json.loads, (runs / "example.jsonl").read_bytes().splitlines()):
        ids = r["ids"]
        if (
            not ids
            or (ids[-1] in stops) != r["stop"]
            or any(t in stops for t in ids[:-1])
            or tok.decode(ids, skip_special_tokens=True) != r["text"]
        ):
            raise ValueError("Check saved reply")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--runs",
        type=Path,
        default=cases.HERE,
        help="Directory with the five evidence files",
    )
    p.add_argument("--smol", type=Path, help="Optional SmolLM2 tokenizer directory")
    p.add_argument("--gemma", type=Path)
    p.add_argument("--qwen", type=Path)
    a = p.parse_args()
    if a.gemma:
        tokens(a.gemma, False, a.runs)
    if a.qwen:
        tokens(a.qwen, True, a.runs)
    if a.smol:
        replies(a.smol, a.runs)
    print(json.dumps(report(a.runs)[0], indent=2))
