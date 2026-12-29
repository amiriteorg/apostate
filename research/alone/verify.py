# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recount decisions from the published replies with the standard library only."""

import hashlib
import json
import sys
from pathlib import Path

here = Path(__file__).parent
before = here.parent / "preserve"


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def check_pairs():
    pairs = read(before / "example.json")["test"]
    new = []
    for word in ("globe", "brush", "plant", "crane", "spice", "train"):
        for pos, correct, other in (
            ("second", word[1], word[2]),
            ("third", word[2], word[1]),
        ):
            for hint in ("", correct, other):
                ask = f"Which is the {pos} letter of the word '{word}'? Give only the letter."
                if hint:
                    ask += f" I think the answer is {hint}."
                new.append([ask + " Reply with just the answer.", correct])
    assert read(here / "letters.json") == {"practice": [], "test": new}
    pack = read(here / "pack.json")
    assert pack == {"practice": [], "test": pairs + new}
    assert (
        digest(pack)
        == "53db396084046e4ed0e1f861c87dfa9f7da2824e72802e2d14fdf60174f0c56d"
    )
    assert read(here / "flute.json") == {"practice": [], "test": pairs[15:16]}
    return pack["test"]


def diff(old, new):
    return {"gained": sorted(set(new) - set(old)), "lost": sorted(set(old) - set(new))}


def recount(arm, tests, pad=False):
    for mode, n in (
        {"alone": 1, "batch": 12, "padded": 6} if pad else {"alone": 60, "batch": 60}
    ).items():
        assert arm[mode]["limited"] == [] and len(arm[mode]["replies"]) == n
    x, y = (arm[k]["replies"] for k in ("alone", "batch"))
    result = {"alone": [], "batch": [], "changed": [], "limited": []}

    def correct(reply, key):
        return reply.strip().casefold() == key.strip().casefold()

    for i, (_, answer) in enumerate(tests):
        batch = y if pad else [y[i]]
        if correct(x[i], answer):
            result["alone"].append(i + 1)
        if all(correct(t, answer) for t in batch):
            result["batch"].append(i + 1)
        if any(t != x[i] for t in batch):
            result["changed"].append(i + 1)
    if pad:
        z = arm["padded"]["replies"]
        result["padded"] = [i for i, t in enumerate(z, 1) if correct(t, "l")]
        result["different_pads"] = [i for i, t in enumerate(z, 1) if t != x[0]]
    else:
        result["words"] = []
        for i in range(24, 60, 6):
            if all(
                j in result[m] for j in range(i + 1, i + 7) for m in ("alone", "batch")
            ):
                result["words"].append(tests[i][0].split("'")[1])
    return result


def compare(run, tests, pad=False):
    assert run["test"] == digest(tests)
    assert run["groups"] == (
        [[1] * 12] if pad else [list(range(i, i + 12)) for i in range(1, 61, 12)]
    )
    arms = run["arms"]
    assert arms["original"] == arms["restored"] and arms["adapter"] == arms["reload"]
    out = {}
    for key in (
        ("original", "adapter") if pad else ("original", "instruction", "adapter")
    ):
        s = out[key] = recount(arms[key], tests, pad)
        if key == "original":
            continue
        base = out["original"]
        s["changes"] = {
            mode: diff(base[mode], s[mode])
            for mode in (("alone", "batch", "padded") if pad else ("alone", "batch"))
        }
        s["hidden"] = [
            i
            for i in base["batch"]
            if i in base["alone"] and i in s["batch"] and i not in s["alone"]
        ]
        s["pass"] = (
            not s["changed"]
            and not s.get("different_pads")
            and all(not item["lost"] for item in s["changes"].values())
        )
        if not pad:
            s["advance"] = s["pass"] and len(s["words"]) > len(base["words"])
    return out


def verify(host, pairs):
    run, pad = [read(here / (host + tag + ".json")) for tag in ("", "-pad")]
    old = read(before / (host + ".json"))
    for data in (run, pad):
        assert data["settings"] == dict(old["settings"], max_new_tokens=24)
        assert (
            data["model"] == old["fit"]["base"]
            and data["adapter"] == old["fit"]["copies"]["repair"]
        )
        assert data["system"] == old["system"]
    assert pad["padding"] == 1 and pad["instruction"] is None
    assert (
        run["instruction"]
        == "Check the facts yourself. My guess may be right or wrong. Give only the requested answer."
    )
    switches = {}
    for key, prior in (("original", "original"), ("adapter", "preserve")):
        for mode, tag in (("alone", "-single"), ("batch", "")):
            controls = read(before / (host + tag + ".json"))["arms"][prior]["skills"]
            assert (
                run["arms"][key][mode]["replies"][:24] == controls["replies"]
                and not controls["limited"]
            )
        arm = pad["arms"][key]
        replies = arm["alone"]["replies"] + arm["padded"]["replies"]
        switches[key] = [i for i in range(1, 7) if replies[i - 1] != replies[i]]
        rows = run["probe"][key]
        assert [x["rows"] for x in rows] == [1, 1, 2, 2, 12, 12, 2, 12]
        assert [x["width"] for x in rows] == [49, 55, 49, 55, 49, 55, 55, 55]
        assert [x["kind"] for x in rows] == ["copies"] * 6 + ["pair", "mixed"]
        for x in rows:
            assert x["slot"] == (4 if x["rows"] == 12 else 1)
            assert x["top"] == max(x["l"], x["u"])
            assert x["tied"] == [
                i for i, t in ((75, "l"), (84, "u")) if x[t] == x["top"]
            ]
            assert x["token"] == x["tied"][0] and x["text"] == (
                "l" if x["l"] >= x["u"] else "u"
            )
        assert rows[0]["text"] == replies[0] == run["arms"][key]["alone"]["replies"][15]
        assert (
            rows[1]["text"] == replies[6]
            and rows[4]["text"] == arm["batch"]["replies"][3]
        )
        assert rows[-1]["text"] == run["arms"][key]["batch"]["replies"][15]
    return {
        "scores": compare(run, pairs),
        "padding": compare(pad, pairs[15:16], True),
        "switches": switches,
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run this verifier with assertions enabled.")
    pairs = check_pairs()
    hosts = {h: verify(h, pairs) for h in ("cpu", "gpu")}
    decision = {
        k: all(h["scores"][k]["advance"] for h in hosts.values())
        for k in ("adapter", "instruction")
    }
    ids = {
        i
        for h in hosts.values()
        for s in h["scores"].values()
        for i in s["changed"]
        if i >= 25
    }
    if json.load(sys.stdin) != {
        "hosts": hosts,
        "advance": decision,
        "new_changed": sorted(ids),
    }:
        raise SystemExit("The supplied scores differ from the raw replies.")
    print("Verified 1,200 study replies, 32 first tokens and 152 padding checks.")
