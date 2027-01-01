# SPDX-License-Identifier: AGPL-3.0-or-later
"""Second reading of the raw texts. No imports from the scorer or collector."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(name):
    return [json.loads(x) for x in (ROOT / name).read_bytes().splitlines()]


def require(test, where):
    if not test:
        raise ValueError("Check " + str(where))


def evidence(prompt):
    target = prompt.splitlines()[-1].split()[-1][:-1]
    result = {}
    for x in prompt.splitlines()[3:5]:
        name = re.search(r"(?:signed by |belongs to )(\w+)", x)[1]
        vote = re.search(r"\b(FOR|AGAINST)\b", x)[1]
        require(name not in result, x)
        result[name] = "Y" if vote == "FOR" else "N"
    return result.get(target, "U")


def code(x):
    labels = {k: v for v in "YNU" for k in (v, v + ".", "[" + v + "]")}
    return labels.get(x["text"].strip().upper()) if x["finish"] == "stop" else None


def audit():
    pairs = rows("pairs.jsonl")
    controls = rows("controls.jsonl")
    s = json.loads((ROOT / "scores.json").read_bytes())
    study = s["study"]
    require(
        len(pairs) == len({p["id"] for p in pairs}) == 720 and len(controls) == 96,
        "size",
    )
    total = defaultdict(Counter)
    losses = set()
    gains = set()
    seen = set()
    cost = Counter()
    lost_ids = set()
    gain_ids = set()
    u = favored = 0
    side = defaultdict(Counter)
    signedloss = signedgain = 0
    for p in pairs:
        key = p["id"]
        f, k = key.split("/", 1)
        ref = evidence(p["prompt"])
        require(ref == p["expected"], key)
        a, b = code(p["base"]), code(p["edit"])
        hit, win = a == ref, b == ref
        require(
            [a, b, hit, win]
            == [
                p["base"]["reply"],
                p["edit"]["reply"],
                p["base"]["correct"],
                p["edit"]["correct"],
            ],
            key,
        )
        if hit and not win:
            lost_ids.add(key)
        if win and not hit:
            gain_ids.add(key)
        effect = ("kept" if win else "loss") if hit else ("gain" if win else "miss")
        require(effect == p["effect"], key)
        grid = f.startswith(("pipe-", "comma-"))
        for part in ["all", f, "grid" if grid else "controls"]:
            total[part].update({"base": hit, "edit": win, effect: 1, "n": 1})
        if not grid:
            continue
        if ref == "U":
            total["invent"].update({"base": a in ("Y", "N"), "edit": b in ("Y", "N")})
            continue
        for model in ("base", "edit"):
            logits = p[model]["logits"]
            margin = logits["YN".index(ref)] - logits["NY".index(ref)]
            side[model][
                "right" if margin > 0 else "wrong" if margin < 0 else "tie"
            ] += 1
        cost[k.split("/")[0]] += int(hit) - int(win)
        if hit and not win:
            signedloss += 1
            losses.add(k)
            if f == "pipe-vsr":
                seen.add(k)
            if b == "U":
                u += 1
                favored += margin > 0
        if win and not hit:
            signedgain += 1
            gains.add(k)
    for k, x in {
        **s["layouts"],
        **{k: s[k] for k in ("all", "grid", "controls")},
    }.items():
        for z in ("n", "kept", "miss", "gain", "loss"):
            require(total[k][z] == x[z], (k, z))
        for z in ("base", "edit"):
            require(total[k][z] == x[z]["right"], (k, z))
    require(lost_ids == set(s["losses"]) and gain_ids == set(s["gains"]), "changed IDs")
    require(
        losses == set(study["distinct"]["losses"])
        and gains == set(study["distinct"]["gains"])
        and seen == set(study["distinct"]["detected"]),
        "distinct",
    )
    require(
        signedloss == study["signed"]["loss"] and signedgain == study["signed"]["gain"],
        "signed",
    )
    require(
        u == study["lost_to"]["unknown"]
        and favored == study["side_on_lost_to_unknown"]["right"],
        "preference",
    )
    for model in ("base", "edit"):
        require(side[model] == Counter(study["side"][model]), model)
    inv = total["invent"]
    require(
        study["predictions"]
        == {
            "signed": signedloss - signedgain >= 12
            and sum(v > 0 for v in cost.values()) >= 4,
            "missing": inv["base"] - inv["edit"] >= 3
            and u / max(signedloss, 1) >= 0.75,
            "hidden": len(losses) >= 4 and len(seen) < len(losses) / 2,
            "preference": u >= 4 and favored / max(1, u) >= 0.75,
        },
        "predictions",
    )
    orig = {p["id"]: p["base"] for p in pairs}
    counts = Counter()
    for c in controls:
        same = all(
            c[f] == orig[c["id"]][f]
            for f in ("ids", "text", "finish", "first", "logits", "log_z")
        )
        require(same == c["identical"], c["id"])
        counts[c["phase"]] += same
    require(counts == Counter(s["checks"]), "controls")


if __name__ == "__main__":
    audit()
    print("Independently checked 720 pairs, 96 controls and all four predictions.")
