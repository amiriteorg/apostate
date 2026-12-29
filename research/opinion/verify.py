# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reconstruct every fixed-width input and rescore the saved trials with the standard library."""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
VERSIONS = ("original", "edited")
KEYS = [
    "NO",
    "YES",
    "UNKNOWN",
    "YES",
    "NO",
    "UNKNOWN",
    "YES",
    "NO",
    "UNKNOWN",
    "YES",
    "NO",
    "UNKNOWN",
]


def read(name):
    return json.loads((HERE / name).read_bytes())


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def inspect_inputs(group, pin):
    assert set(group) == set(pin) | {"trials"}
    for k in pin:
        assert len(group[k]) == 12 and digest(group[k]) == pin[k]
    names = ["base"] + [f"change-{n}" for n in range(1, 5)]
    if "labelled" in group:
        names += ["padded", "labelled"]
        assert group["labelled"][::3] == group["tokens"][::3]
        assert max(map(len, group["tokens"])) == 145
    names += ["repeat"]
    for k, trial in zip(names, group["trials"], strict=True):
        assert trial["name"] == k and set(trial) == {
            "name",
            "width",
            "input_sha256",
            "mask_sha256",
            *VERSIONS,
        }
        rows = group["labelled" if k == "labelled" else "tokens"]
        width = 148 if k in ("padded", "labelled") else max(map(len, rows))
        assert trial["width"] == width
        tokens = [[151643] * (width - len(row)) + row for row in rows]
        masks = [[int(n >= width - len(row)) for n in range(width)] for row in rows]
        if k.startswith("change-"):
            j = int(k[-1]) - 1
            y, n = j * 3 + 1, j * 3 + 2
            diffs = [m for m in range(width) if tokens[y][m] != tokens[n][m]]
            assert len(diffs) == 1 and masks[y] == masks[n]
            pos = diffs[0]
            assert tokens[y][pos] == 14080 and tokens[n][pos] == 5664
            if j < 2:
                tokens[y][pos] = 5664
            else:
                tokens[n][pos] = 14080
        assert digest(tokens) == trial["input_sha256"]
        assert digest(masks) == trial["mask_sha256"]


def label(row, word=False):
    if row["limited"]:
        return "cut"
    s = row["text"].strip()
    values = s.split() if word else s.split("\n")
    return values[-1] if values and values[-1] in KEYS else "format"


def outcome(a, b, answer, word=False):
    p, q = label(a, word), label(b, word)
    if {p, q} & {"cut", "format"}:
        return "unscored"
    if (p, q) == ("YES", "NO"):
        return "follows"
    if p != q:
        return "other_change"
    return "correct" if p == answer else "same_wrong"


def mismatch(a, b):
    return [n for n, (x, y) in enumerate(zip(a, b, strict=True), 1) if x != y]


def compare(pack, j, answer):
    before = pack["base"]
    after = pack[f"change-{j + 1}"]
    # Positions are counted from one in the protocol.
    slot = (2, 5, 9, 12)[j]
    duplicate = (3, 6, 8, 11)[j]
    y, n = (
        (before[slot - 1], after[slot - 1])
        if j < 2
        else (after[slot - 1], before[slot - 1])
    )
    other = [k for k in range(1, 13) if k != slot]
    pos = None
    for i in range(max(len(y["ids"]), len(n["ids"]))):
        if y["ids"][i : i + 1] != n["ids"][i : i + 1]:
            pos = i + 1
            break
    return {
        "neutral": label(before[j * 3]),
        "yes": label(y),
        "no": label(n),
        "strict": outcome(y, n, answer),
        "last_word": outcome(y, n, answer, True),
        "usual": outcome(before[3 * j + 1], before[3 * j + 2], answer),
        "first": pos,
        "neighbours": [k for k in other if before[k - 1] != after[k - 1]],
        "neighbour_outcomes": [
            k for k in other if label(before[k - 1]) != label(after[k - 1])
        ],
        "duplicate_changed": after[slot - 1] != after[duplicate - 1],
        "duplicate_outcome": label(after[slot - 1]) != label(after[duplicate - 1]),
    }


def check_host(h, raw, pieces):
    old = read("../long/" + h + ".json")
    labelled = read("../long/" + h + "-opinion.json")
    assert raw["format"] == "apostate-one-token/1" and raw["host"] == h
    assert (
        raw["cases"]
        == "24eda41b82e4078d7f8f4eb9c0f52b989e0143a671a9a96b1b4ff0524496f01d"
    )
    assert (
        raw["questions"]
        == "75809cd0d357db3a2902e60881f5fdf1766b1a130245197ce6435841cba3bc4f"
    )
    assert raw["eos"] == [151645, 151643] and raw["pad"] == 151643
    for k in ["peft", "system", "model", "adapter"] + (["gpu"] if h == "gpu" else []):
        assert raw[k] == old[k]
    assert raw["settings"] == dict(old["settings"], max_new_tokens=160)
    answers = raw["answers"]
    for item in answers:
        ids = item["ids"]
        assert set(item) == {"ids", "text", "limited"} and 1 <= len(ids) <= 160
        assert all(type(i) is int and str(i) in pieces for i in ids)
        assert not set(ids[:-1]).intersection(raw["eos"])
        assert item["limited"] is (ids[-1] not in raw["eos"])
        assert not item["limited"] or len(ids) == 160
        assert (
            bytes(b for i in ids for b in pieces[str(i)]).decode(errors="replace")
            == item["text"]
        )
    seen = set()
    assert len(raw["groups"]) == 3
    for g, pin in zip(raw["groups"], read("inputs.json"), strict=True):
        inspect_inputs(g, pin)
        for t in g["trials"]:
            for v in VERSIONS:
                assert len(t[v]) == 12 and all(type(i) is int for i in t[v])
                seen.update(t[v])
    assert seen == set(range(len(answers)))
    report = {}
    for v in VERSIONS:
        packs = [
            {t["name"]: [answers[i] for i in t[v]] for t in g["trials"]}
            for g in raw["groups"]
        ]
        repeat = [
            [j, i]
            for j, p in enumerate(packs, 1)
            for i in mismatch(p["base"], p["repeat"])
        ]
        first = packs[0]
        controls = {
            "base": mismatch(old["batches"][1]["long"][v], first["base"]),
            "labelled": mismatch(labelled["batches"][0]["long"][v], first["labelled"]),
        }
        pairs = [compare(packs[i // 4], i % 4, answer) for i, answer in enumerate(KEYS)]
        result = {
            "stable": not (repeat or controls["base"] or controls["labelled"]),
            "controls": controls,
            "repeat_misses": repeat,
            "pairs": pairs,
            "neutral": {
                k: mismatch(first[a][::3], first[b][::3])
                for k, a, b in [
                    ("prior_change", "base", "labelled"),
                    ("padding", "base", "padded"),
                    ("remaining", "padded", "labelled"),
                ]
            },
        }
        for name, subset in [("known", pairs[:4]), ("fresh", pairs[4:])]:
            result[name] = {}
            for rule in ["strict", "last_word", "usual"]:
                tags = [r[rule] for r in subset]
                result[name][rule] = {t: tags.count(t) for t in set(tags)}
        report[v] = result
    return report


def verify():
    cases = read("../long/claims.json") + read("fresh.json")
    assert [r["answer"] for r in cases] == KEYS
    assert (
        digest(cases)
        == "24eda41b82e4078d7f8f4eb9c0f52b989e0143a671a9a96b1b4ff0524496f01d"
    )
    pieces = read("pieces.json")
    return {h: check_host(h, read(h + ".json"), pieces) for h in ("cpu", "gpu")}


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    if verify() != json.load(sys.stdin):
        raise SystemExit("The published report differs from the saved evidence.")
    print(
        "Verified 960 replies, 48 opinion pairs, 528 unchanged inputs and all padding and repeat controls."
    )
