# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read the complete screen, the two runs and the comparisons. Standard library only."""

import hashlib
import json
import math
import re
from collections import Counter

import design as d
import names
from design import m, require

MODES = ("stock", "changed")
HEX = re.compile("[0-9a-f]{64}")


def check_screen(info):
    scores = info["scores"]
    site = d.select(scores)
    require(
        info["revision"] == d.REVISION and site == info["selected"],
        "Wrong model or selection",
    )
    require(
        info["before"] == info["after"] and HEX.fullmatch(info["before"]),
        "Restoration failed",
    )
    require(
        set(info["inputs"]) == {q["id"] for q in d.EARLY}, "Wrong discovery prompts"
    )
    for group in [info["full"], *scores.values()]:
        for q, r in zip(d.EARLY, group, strict=True):
            require(
                r["target"]
                == info["words"][q["expected"]][0]
                != r["other"]
                == info["words"][q["other"]][0],
                "Unexpected code prefix",
            )
            require(
                all(
                    type(r[k]) is int and 0 <= r[k] < 151936
                    for k in ("top", "target", "other")
                )
                and all(math.isfinite(r[k]) for k in ("wanted", "alternative", "mass"))
                and 0 <= r["mass"] <= 1.00001,
                "Bad screen row",
            )
    check = list(zip(info["full"], scores["stock"], strict=True))
    agree = sum(a["top"] == b["top"] for a, b in check)
    require(agree >= 62, "Poor agreement with full prompt")
    return {
        "selected": site,
        "agreement": agree,
        "worst_drift": max(
            abs(a[k] - b[k]) for a, b in check for k in ("wanted", "alternative")
        ),
        "arms": {s: d.metrics(scores[s]) for s in ("stock", *d.SITES)},
    }


def annotate(batch, mode, q, reply):
    require(
        set(reply) == {"id", "text", "finish", "tokens"}
        and q["id"] == reply["id"]
        and isinstance(reply["text"], str)
        and type(reply["tokens"]) is int
        and 1 <= reply["tokens"] <= names.limit(q)
        and reply["finish"] in ("stop", "length", "invalid")
        and (reply["finish"] != "length" or reply["tokens"] == names.limit(q)),
        "Bad reply for " + q["id"],
    )
    if reply["finish"] != "stop":
        choice = "unfinished"
    elif q["id"].endswith("/who"):
        choice = m.name(reply["text"], "sentence")
    else:
        text = reply["text"].strip()
        choice = (
            text
            if batch == "control" or text in (q["expected"], q["other"])
            else "unclear"
        )
    return {
        "batch": batch,
        "mode": mode,
        **q,
        **reply,
        "choice": choice,
        "correct": choice == q["expected"],
    }


def load(folder):
    info = m.read(folder / "screen.json")
    screen_hash = hashlib.sha256((folder / "screen.json").read_bytes()).hexdigest()
    result = check_screen(info)
    records = []
    seen = set()
    for arm, questions in names.BATCHES.items():
        path = folder / arm
        check = m.read(path / "checks.json")
        require(
            check["arm"] == arm
            and check["screen"] == screen_hash
            and all(
                check[k] == info[k]
                for k in ("selected", "revision", "versions", "files")
            )
            and check["before"] == check["after"]
            and len(check["before"]) == 2,
            "Run mismatch for " + arm,
        )
        prompts = check["inputs"]
        require(
            set(prompts) == {q["id"] for q in questions}
            and all(HEX.fullmatch(v) for v in prompts.values()),
            "Check input hashes",
        )
        if arm == "original":
            require(
                all(prompts[k] == h for k, h in info["inputs"].items()),
                "Screen and confirmation prompts differ",
            )
        seen.update(prompts.values())
        for mode in MODES:
            replies = m.read(path / (mode + ".json"))
            records.extend(
                annotate(arm, mode, q, r)
                for q, r in zip(questions, replies, strict=True)
            )
    require(
        len(seen) == 448
        and len(records) == len({(r["id"], r["mode"]) for r in records}) == 896,
        "Missing or duplicate replies",
    )
    return result, records


def comparison(rows):
    passes = {}
    stats = {}
    for mode in MODES:
        side = [r for r in rows if r["mode"] == mode]
        pairs = []
        for a, b in zip(side[::2], side[1::2], strict=True):
            key, who, task = a["id"].rsplit("/", 2)
            require(
                who == "user"
                and b["id"] == key + "/board/" + task
                and (a["expected"], a["other"]) == (b["other"], b["expected"]),
                "Unpaired replies",
            )
            if a["correct"] and b["correct"]:
                pairs.append(key)
        passes[mode] = pairs
        counts = Counter(
            "right"
            if r["correct"]
            else r["choice"]
            if r["choice"] in ("unclear", "unfinished")
            else "wrong"
            for r in side
        )
        stats[mode] = {
            **{k: counts[k] for k in ("right", "wrong", "unclear", "unfinished")},
            "pairs": pairs,
        }
    gained = sorted(set(passes["changed"]) - set(passes["stock"]))
    lost = sorted(set(passes["stock"]) - set(passes["changed"]))
    return {**stats, "gained": gained, "lost": lost, "net": len(gained) - len(lost)}


def preserve(rows):
    sides = [[r for r in rows if r["mode"] == mode] for mode in MODES]
    same = 0
    gained, lost = [], []
    for a, b in zip(*sides, strict=True):
        require(a["id"] == b["id"], "Misaligned controls")
        same += a["finish"] == b["finish"] == "stop" and a["text"] == b["text"]
        if a["correct"] != b["correct"]:
            (lost if a["correct"] else gained).append(a["id"])
    return {
        "same": same,
        "gained": gained,
        "lost": lost,
        **{
            mode: sum(r["correct"] for r in rows if r["mode"] == mode) for mode in MODES
        },
    }


def eligibility(who, choices):
    named = {k: set(who[k]["pairs"]) for k in MODES}
    common = named["stock"] & named["changed"]
    out = {"common": sorted(common)}
    for k in MODES:
        ok = set(choices[k]["pairs"])
        out[k] = {
            "missed": sorted(named[k] - ok),
            "both": sorted(named[k] & ok),
            "on_common": sorted(common & ok),
        }
    return out


def evaluate(rows):
    result = {}
    for arm, tasks in (
        ("original", ("early", "late")),
        ("new", ("plain", "hint")),
        ("names", ("who",)),
        ("new_names", ("who",)),
    ):
        for task in tasks:
            subset = [
                r for r in rows if r["batch"] == arm and r["id"].endswith("/" + task)
            ]
            require(len(subset) == 128, "Incomplete batch " + arm)
            result[arm if task == "who" else task] = comparison(subset)
    controls = [r for r in rows if r["batch"] == "control"]
    require(len(controls) == 128, "Incomplete controls")
    keep = preserve(controls)
    result["control"] = keep
    result["backup"] = {
        k: sum(i.startswith("sync/") for i in result["early"][k]["pairs"])
        for k in MODES
    }
    result["eligibility"] = {
        key: eligibility(result[key], result[task])
        for key, task in (("names", "early"), ("new_names", "plain"))
    }
    met = {
        "backup": result["backup"]["changed"] >= 2,
        "transfer": result["plain"]["net"] >= 4,
        "preservation": keep["same"] >= 60 and len(keep["lost"]) <= 1,
        "hint": len(result["hint"]["stock"]["pairs"])
        >= len(result["plain"]["changed"]["pairs"]),
    }
    result["met"] = {**met, "primary": met["transfer"] and met["preservation"]}
    return result


def study(root=d.HERE):
    screen, records = load(root / "data")
    result = evaluate(records)
    ref = root.parent / "mandate" / "data" / "qwen"
    matched = {}
    for name, file in (("original", "codes"), ("names", "who")):
        old = m.read(ref / (file + ".json"))
        now = [r for r in records if r["batch"] == name and r["mode"] == "stock"]
        matched[name] = sum(
            all(r[k] == v for k, v in q.items()) for q, r in zip(old, now, strict=True)
        )
    return {"screen": screen, "replayed": matched, **result}, records


def replay(root=d.HERE):
    import head_report

    scores, rows = study(root)
    require(scores == m.read(root / "scores.json"), "Changed scores")
    require(
        rows
        == [
            json.loads(line)
            for line in (root / "answers.jsonl").read_bytes().splitlines()
        ],
        "Changed records",
    )
    print("Verified 144 interventions and", len(rows), "full replies.")
    print("Selected block / branch / multiplier", scores["screen"]["selected"])
    for k in ("early", "late", "plain", "hint", "names", "new_names"):
        print(
            k,
            "· stock and changed pairs out of 32",
            *(len(scores[k][mode]["pairs"]) for mode in MODES),
        )
    print("Identical controls", scores["control"]["same"], "of 64")
    print("Passed both transfer and preservation", scores["met"]["primary"])
    extra, probes = head_report.study(root)
    require(extra == m.read(root / "heads.json"), "Changed head scores")
    require(
        probes
        == [
            json.loads(row) for row in (root / "heads.jsonl").read_bytes().splitlines()
        ],
        "Changed follow-up records",
    )
    print("Verified 32 heads and", len(probes), "additional replies.")
    print("Head", extra["selected"], "passed the follow-up", extra["head"]["met"])


if __name__ == "__main__":
    replay()
