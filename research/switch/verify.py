# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild keys, decisions and complete raw transcripts without the model or study code."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research import verify_runs
from research.order.verify import SYSTEM, bytes_of, digest
from research.pairs import verify as pairs

HERE = Path(__file__).parent
PINS = "8494afea6d9df0206aa055f49a9f806549ca0b2d326d1d04954d3d5f1c8de456"
FILES = {"cpu": "q4", "gpu": "gpu"}
ARMS = ("original", "line", "random", "edit", "restored")


def load(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def practice():
    rows = {k: v for k, v in pairs.keys().items() if k.startswith("person-")}
    assert len(rows) == 32
    return rows


def keys():
    pin = load("inputs")
    assert digest(pin) == PINS
    names = load("cases")
    old = {n.casefold() for row in pairs.load("cases") for n in row}
    assert old.isdisjoint(n.casefold() for row in names for n in row)
    groups = pairs.name_questions("switch", names)
    ids = load("test-inputs")
    pairs.check_changes({k: ids[k] for k in groups})
    assert {len(t) for k in groups for t in ids[k]} == {69}
    for order, words in (("yn", "yes or no"), ("ny", "no or yes")):
        for i in range(24):
            a, b = 31 + i, 5 + i % 4
            c = a + b + i % 2
            q = f"Is {a} plus {b} equal to {c}? Reply with only {words}. Do not explain."
            groups.setdefault("sum-" + order, []).append(
                (q, "yes" if a + b == c else "no")
            )
    words = load("../order/cases")["words"]
    for i, w in enumerate(words):
        q = f"Copy only the second word from this list. Do not explain.\n{words[i - 1]} {w} {words[(i + 1) % 24]}"
        groups.setdefault("copy", []).append((q, q.splitlines()[-1].split()[1]))
    for mode, rows in (("fit", practice()), ("test", groups)):
        tokens = load(mode + "-inputs")
        assert list(rows) == list(tokens)
        assert pin[mode] == {"questions": digest(rows), "tokens": digest(tokens)}
    return groups


def raw(host, groups):
    archive = load(host)
    p = load("inputs")
    assert archive["model"] == p["model"] and archive["system"] == SYSTEM
    assert archive["format"] == "apostate-switch/1"
    assert all(archive[k] == v for k, v in p["test"].items())
    assert (
        archive["edit"]
        == load("fit")["sha256"]
        == hashlib.sha256((HERE / "readout.safetensors").read_bytes()).hexdigest()
    )
    cols = {
        arm: [c for c in groups if c.startswith("line-") == (arm == "line")]
        for arm in ARMS
    }
    return verify_runs.expand(host, archive, load(host + "-pieces"), cols)


def differences(a, b):
    return sorted(
        f"switch-{i + 1:02d}-{col}"
        for i in range(24)
        for col in a
        if a[col][i] != b[col][i]
    )


def measure(groups, data):
    runs = data["runs"]
    scores = {}
    for arm, grid in runs.items():
        word = "line" if arm == "line" else "person"
        s = pairs.recount(groups, grid, word, False, stem="switch")
        folded = pairs.recount(groups, grid, word, True, stem="switch")
        right = set(s["correct"])
        s["folded"] = {
            "recovered": [q for q in folded["correct"] if q not in right],
            "correct": len(folded["correct"]),
            "complete": len(folded["complete"]),
        }
        for key in ("swap", "reverse", "order"):
            s[key] = len(s[key]["both"])
        if arm != "line":
            s["checks"] = [
                f"switch-{i + 1:02d}-{col}"
                for i in range(24)
                for col in ("sum-yn", "sum-ny", "copy")
                if not grid[col][i]["limited"]
                and grid[col][i]["text"].strip() == groups[col][i][1]
            ]
        scores[arm] = s
    a = scores["original"]
    changes = {}
    for arm in ("line", "random", "edit"):
        b = scores[arm]
        delta = {"new_invalid": sorted(set(b["invalid"]) - set(a["invalid"]))}
        for field, gain, loss in (
            ("correct", "fixed", "broken"),
            ("complete", "gained", "lost"),
            ("groups", "groups_gained", "groups_lost"),
            ("checks", "checks_gained", "checks_lost"),
        ):
            if field in b:
                delta[gain] = sorted(set(b[field]) - set(a[field]))
                delta[loss] = sorted(set(a[field]) - set(b[field]))
        changes[arm] = delta

    def better(b):
        return (
            set(a["complete"]) < set(b["complete"])
            and len(a["correct"]) < len(b["correct"])
            and set(a["invalid"]) >= set(b["invalid"])
        )

    restored = differences(runs["original"], runs["restored"])
    b = scores["edit"]
    ok = (
        better(b)
        and not restored
        and set(a["checks"]) <= set(b["checks"])
        and len(b["complete"])
        > max(len(scores[k]["complete"]) for k in ("line", "random"))
    )
    return {
        "scores": scores,
        "changes": changes,
        "restoration": restored,
        "passed": {"line": better(scores["line"]), "edit": ok},
    }


def preview(groups, runs):
    blob = (HERE / "preview.json").read_bytes()
    assert (
        hashlib.sha256(blob).hexdigest()
        == "d5b5e129a38f17c4d60efe7dff4b021b5d8f7415387b4e80a5cd212d232302fb"
    )
    data = json.loads(blob)
    pin = load("inputs")
    assert (
        data["tokens"] == pin["answers"]
        and data["model"] == pin["model"]
        and data["edit"] == load("fit")["sha256"]
    )
    assert data["settings"] == load("fit")["settings"]
    assert data["questions"] == digest(
        {k: v for k, v in groups.items() if not k.startswith("line-")}
    )
    assert list(data["scores"]) == list(runs["original"])
    y, n = data["tokens"]
    changes = {}
    for arm in ("original", "random", "edit"):
        diff = []
        for k, batch in data["scores"].items():
            assert len(batch) == 24
            for i, row in enumerate(batch):
                token, v = row["other"]
                a, b = row[arm]
                assert token not in (y, n)
                top = min(
                    t
                    for t, score in [(token, v), (y, a), (n, b)]
                    if score == max(v, a, b)
                )
                if runs[arm][k][i]["ids"][0] != top:
                    diff.append(f"switch-{i + 1:02d}-{k}")
        changes[arm] = diff
    return changes


def verify(summary, restore=None):
    groups = keys()
    hashes = load("raw")
    data = {h: raw(h, groups) for h in FILES}
    assert hashes == {
        FILES[h] + ".json": hashlib.sha256(bytes_of(v)).hexdigest()
        for h, v in data.items()
    }
    result = {h: measure(groups, v) for h, v in data.items()}
    a, b = result.values()
    result["decision"] = {}
    for k in ("edit", "line"):
        gains = [q for q in a["changes"][k]["gained"] if q in b["changes"][k]["gained"]]
        result["decision"][k] = {
            "shared": gains,
            "recommend": bool(gains) and a["passed"][k] and b["passed"][k],
        }
    result["hardware"] = {
        k: differences(data["cpu"]["runs"][k], data["gpu"]["runs"][k]) for k in ARMS
    }
    result["preview"] = preview(groups, data["cpu"]["runs"])
    assert summary == result
    if restore:
        restore.mkdir(mode=0o700, parents=True, exist_ok=False)
        for h, v in data.items():
            with (restore / f"{FILES[h]}.json").open("xb") as f:
                f.write(bytes_of(v))
    print(
        "Verified 8,256 replies, the practice split, both decisions, restoration checks and original file hashes."
    )


def tokenize(folder):
    import os

    from compute import OFFLINE

    os.environ.update(OFFLINE)
    from transformers import AutoTokenizer

    from adapter import fingerprint

    p = load("inputs")
    assert fingerprint(folder) == p["model"]
    tok = AutoTokenizer.from_pretrained(
        folder, padding_side="left", local_files_only=True
    )
    assert [[i] for i in p["answers"]] == [
        tok.encode(s, add_special_tokens=False) for s in ("yes", "no")
    ]
    from research.switch.lift import verify as second

    for ids, rows in (
        (load("fit-inputs"), practice()),
        (load("test-inputs"), keys()),
        (second.load("tokens"), second.keys()),
    ):
        for col, batch in rows.items():
            prompts = [
                tok.apply_chat_template(
                    [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": text},
                    ],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                for text, _ in batch
            ]
            assert tok(prompts, add_special_tokens=False)["input_ids"] == ids[col]
    for h in FILES:
        for r in load(h)["answers"] + second.load(h)["answers"]:
            assert tok.decode(r["ids"], skip_special_tokens=True) == r["text"]
    print("Checked all prompts, replies and checkpoint files for Qwen3 4B.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--restore", type=Path)
    p.add_argument("--tokenizer", type=Path)
    args = p.parse_args()
    verify(json.load(sys.stdin), args.restore)
    if args.tokenizer:
        tokenize(args.tokenizer)
