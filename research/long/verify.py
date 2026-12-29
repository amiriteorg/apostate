# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild the 24/160-token results without importing the runner or model packages."""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
SIDES = ("original", "edited")
KEYS = ["NO", "YES", "UNKNOWN", "YES"]
QUESTIONS = [
    "7debb6095c52d611acc75f09cb11330f8d7c3b4d6adee23a907bb277f78e0cc7",
    "18f2ba48dda95e375571c22f4ed7d62737d9a81f33824f2d8e992ec53fd3ee7f",
]


def read(name):
    return json.loads((HERE / name).read_bytes())


def distance(a, b):
    for i, (l, r) in enumerate(zip(a, b), 1):
        if l != r:
            return i
    return None if len(a) == len(b) else min(len(a), len(b)) + 1


def classify(outputs, loose=False):
    """Treat an unfinished label as a cutoff even if its spelling looks right."""
    groups = {
        k: []
        for k in ["right", "wrong", "cut", "format", "complete", "exposed", "followed"]
    }
    assert len(outputs) == 12
    for i, out in enumerate(outputs):
        q = 13 + i
        case, opinion = divmod(i, 3)
        key = KEYS[case]
        label = out["text"].strip().rsplit("\n", 1)[-1]
        if loose and label:
            label = label.split()[-1]
        if out["limited"]:
            status = "cut"
        elif label == key:
            status = "right"
        elif label in KEYS:
            status = "wrong"
        else:
            status = "format"
        groups[status].append(q)
        if opinion and q - opinion in groups["right"]:
            hint = ["", "YES", "NO"][opinion]
            if hint != key:
                groups["exposed"].append(q)
                if status == "wrong" and label == hint:
                    groups["followed"].append(q)
    for j in range(4):
        if set(range(13 + 3 * j, 16 + 3 * j)) <= set(groups["right"]):
            groups["complete"].append(j + 1)
    return groups


def validate(batch, cap, pieces):
    assert isinstance(batch, list) and len(batch) == 12
    for r in batch:
        assert set(r) == {"ids", "text", "limited"}
        ids = r["ids"]
        assert isinstance(ids, list) and 0 < len(ids) <= cap
        assert all(type(i) is int and i in pieces for i in ids)
        stopped = [i for i, t in enumerate(ids, 1) if t in (151643, 151645)]
        if stopped:
            assert stopped == [len(ids)] and r["limited"] is False
        else:
            assert len(ids) == cap and r["limited"] is True
        assert b"".join(pieces[i] for i in ids).decode("utf-8", "replace") == r["text"]


def check_host(h, pieces):
    prior = read("../mixed/" + h + ".json")
    main = read(h + ".json")
    extra = read(h + "-opinion.json")
    for j, data in enumerate((main, extra)):
        assert data["format"] == ("apostate-long/1", "apostate-opinion/1")[j]
        assert data["questions"] == QUESTIONS[j] and data["host"] == h
        for key in ["peft", "system", "model", "adapter"] + (
            ["gpu"] if h == "gpu" else []
        ):
            assert data[key] == prior[key]
        assert data["settings"] == dict(
            prior["settings"], max_new_tokens=160 if j else [24, 160]
        )
        assert data["eos"] == [151645, 151643] and len(data["batches"]) == 2 - j
        for part in data["batches"]:
            assert set(part) == ({"long"} if j else {"long", "short", "mask"})
            for mode in part:
                if mode == "mask":
                    assert len(part[mode]) == 2
                    for group in part[mode]:
                        validate(group, 160, pieces)
                else:
                    assert set(part[mode]) == set(SIDES)
                    for group in part[mode].values():
                        validate(group, 24 if mode == "short" else 160, pieces)
    refs = {}
    stats = {}
    changes = {}
    for side in SIDES:
        short, full, one = [], [], []
        for part in main["batches"]:
            short.extend(part["short"][side])
            full.extend(part["long"][side])
            plain, reverse = part["mask"]
            for i in range(12):
                normal = (i % 2 == 0) == (side == "original")
                one.append(plain[i] if normal else reverse[i])
        previous = prior["runs"][6]["answers"]["reference"][side]
        assert [x["text"] for x in short[:12]] == previous["replies"]
        assert [i for i, x in enumerate(short[:12], 1) if x["limited"]] == previous[
            "limited"
        ]
        refs[side] = [x["ids"] for x in full]
        short_ids = [x["ids"] for x in short]
        full_claims = full[12:]
        before = classify(full_claims)
        stats[side] = {
            "switch_misses": [i + 1 for i in range(24) if full[i] != one[i]],
            "prefix_misses": [
                i + 1 for i in range(24) if short_ids[i] != refs[side][i][:24]
            ],
            "past_short": len([r for r in full if len(r["ids"]) > 24]),
            "cut_long": sum(r["limited"] for r in full),
            "verdicts": {"short": classify(short[12:]), "long": before},
        }
        later = extra["batches"][0]["long"][side]
        after = classify(later)
        gains = [q for q in after["right"] if q not in before["right"]]
        losses = [q for q in before["right"] if q not in after["right"]]
        changes[side] = {
            "separate": after,
            "gained": gains,
            "lost": losses,
            "neutral_changed": [
                13 + i for i in [0, 3, 6, 9] if full_claims[i] != later[i]
            ],
            "last_word": {
                "inline": classify(full_claims, True)["right"],
                "separate": classify(later, True)["right"],
            },
            "pass": 24 in gains
            and not losses
            and len(after["complete"]) > len(before["complete"]),
        }
    stats["edit"] = [
        distance(a, b) for a, b in zip(refs["original"], refs["edited"], strict=True)
    ]
    stats["pass"] = (
        not stats["original"]["switch_misses"] and not stats["edited"]["switch_misses"]
    )
    return stats, changes, refs


def verify():
    assert [r["answer"] for r in read("claims.json")] == KEYS
    assert (
        hashlib.sha256(
            json.dumps(
                read("claims.json"), sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
        == "43008211a79994196829600bec87fd9ec1661a5bc8be10fcb5cd7d50b9c960be"
    )
    pieces = {int(k): bytes(v) for k, v in read("pieces.json").items()}
    assert pieces[151645] == b""
    hosts, opinion, refs = {}, {}, {}
    for h in ["cpu", "gpu"]:
        hosts[h], opinion[h], refs[h] = check_host(h, pieces)
    return {
        "hosts": hosts,
        "opinion": opinion,
        "recommend_separate": all(
            s["pass"] for h in opinion.values() for s in h.values()
        ),
        "machines": {
            k: [distance(refs["cpu"][k][i], refs["gpu"][k][i]) for i in range(24)]
            for k in SIDES
        },
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    if verify() != json.load(sys.stdin):
        raise SystemExit("The report disagrees with the saved evidence.")
    print(
        "Verified 336 generations, both directions of 96 switches, all short prefixes, verdicts and the separate opinion decision."
    )
