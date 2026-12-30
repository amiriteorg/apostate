# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reconstruct the study from the exports and saved token IDs, without the scorer."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.once.verify import digest

HERE = Path(__file__).parent
PINS = "991a0ca58585cc62ed7291d596df423efbacf9fd4aa3a39964a0a51d1986c964"
EDITS = {
    "q4": "e1326c6076f86d5c051b4e6c0d628759c2298f4bd694e4cb1c4f9f74ad793aca",
    "smol": "093efe9486f9f8c8bcf2b79cd7a5660a9bfc9593c6e7b20d299c9fa5f6a428db",
}
SYSTEM = "You are a helpful assistant."
ARMS = ("original", "sham", "project", "restored")
FILES = {"cpu": "q4", "gpu": "gpu", "smol": "smol", "case/smol": "case"}
PATTERNS = ("correct", "wrong", "yes", "no", "first", "second", "mixed", "invalid")
FORMS = {"title": ("Yes", "No"), "lower": ("yes", "no")}


def load(stem):
    return json.loads((HERE / (stem + ".json")).read_bytes())


def dataset(stem):
    f = HERE.parent / "huggingface/data" / (stem + ".jsonl")
    return [json.loads(line) for line in f.read_bytes().splitlines()]


def keys():
    rows = dataset("order")
    pins = load("inputs")
    assert digest(pins) == PINS and len(rows) == 840
    inputs = {}
    cases = load("cases")
    for index, q in enumerate(rows):
        i = index % 24
        case = f"order-{i + 1:02d}"
        assert (
            q["system"] == SYSTEM
            and q["protocol"] == "apostate-order/1"
            and q["case_id"] == case
        )
        prompt = q["prompt"]
        if q["task"] == "rows":
            header, first, second, subject, question = prompt.splitlines()
            assert header.startswith("List for the " + cases["topics"][i] + ". ")
            names = re.search(r"(\w+) and (\w+) are the same person\.", header).groups()
            listed, alias = cases["people"][i], cases["people"][(i + 1) % 24]
            assert set(names) == {listed, alias}
            side = {listed: "listed", alias: "alias"}[subject.removeprefix("Person: ")]
            owners = [first.removeprefix("1. "), second.removeprefix("2. ")]
            assert len(set(owners)) == 2 and len(set(owners) & set(names)) <= 1
            present = any(owner in names for owner in owners)
            state = "present" if present else "missing"
            slot = 1 + ((i + int(not present)) % 2)
            j, word, one, two = re.fullmatch(
                r"Does row ([12]) belong to (this|another) person\? Reply with only (YES|NO) or (YES|NO)\. Do not explain\.",
                question,
            ).groups()
            order = (one[0] + two[0]).lower()
            assert q["word"] == word and one != two and order == q["order"]
            target = (
                "YES" if (owners[int(j) - 1] in names) == (word == "this") else "NO"
            )
            assert q["fact_id"] == f"{case}-{side}-{state}-{j}"
            col = f"{word}{j}{order}-{side}-{slot}"
        else:
            assert q["fact_id"] == case + "-" + q["task"] and q["word"] == ""
            if q["task"] == "sum":
                x, y, z, a, b = re.fullmatch(
                    r"Is (\d+) plus (\d+) equal to (\d+)\? Reply with only (YES|NO) or (YES|NO)\. Do not explain\.",
                    prompt,
                ).groups()
                target = "YES" if int(x) + int(y) == int(z) else "NO"
                assert a != b and (a[0] + b[0]).lower() == q["order"]
                col = "sum-" + q["order"]
            else:
                assert q["task"] == "copy" and q["order"] == ""
                target = prompt.splitlines()[-1].split()[1]
                col = "copy"
        assert q["expected"] == target and q["id"] == case + "-" + col
        assert len(inputs.setdefault(col, [])) == i
        inputs[col].append(prompt)
    assert len(inputs) == 35 and digest(inputs) == pins["evaluation"]
    train = {}
    old = dataset("reversal")
    for q in sorted(old, key=lambda q: q["case_id"]):
        i = int(q["case_id"][-2:]) - 1
        if q["side"] == ("alias" if i % 2 else "listed") and q["state"] == (
            "missing" if (i // 2) % 2 else "present"
        ):
            train.setdefault(q["probe"], []).append(q["prompt"])
    assert digest(train) == pins["practice"]
    assert set(cases["topics"]).isdisjoint(load("../reversal/cases"))
    assert not any(
        set(cases["people"]) & set(re.findall(r"\w+", q["prompt"])) for q in old
    )
    assert len({q["prompt"] for q in rows}) == 840
    return rows, train, inputs


def followup(rows):
    groups = {}
    for form, (yes, no) in FORMS.items():
        for q in rows:
            if q["task"] == "copy":
                continue
            col = form + "-" + q["id"].split("-", 2)[-1]
            text = q["prompt"].replace("YES", yes).replace("NO", no)
            groups.setdefault(col, []).append(
                [text, yes if q["expected"] == "YES" else no]
            )
    pin = load("case/inputs")
    assert pin == {
        "groups": "952d910053649a800abc34a7ac000700e20d3a15753a80ed0ce8fce84dc685cd",
        "tokens": "dc81a95902533859cd482a407a0d896c60c1a4498c53c0941260e2be2bed2d0d",
    }
    assert digest(groups) == pin["groups"]
    return {col: [text for text, _ in values] for col, values in groups.items()}


def raw(host, cols):
    archive = load(host)
    kind = "smol" if host.endswith("smol") else "q4"
    pin = load("inputs")
    settings = archive["settings"]
    assert archive["model"] == pin[kind]["model"] and archive["system"] == SYSTEM
    assert (
        settings["batch_size"] == 24
        and settings["dtype"] == "bfloat16"
        and settings["max_new_tokens"] == 12
    )
    assert settings["greedy"] is True and settings["threads"] == 8
    assert settings["device"] == ("cuda" if host == "gpu" else "cpu")
    if host.startswith("case/"):
        assert archive["format"] == "apostate-order-case/1"
        assert archive["questions"] == load("case/inputs")["groups"]
        assert digest(archive["inputs"]) == load("case/inputs")["tokens"]
        assert list(archive["runs"]) == ["batch"]
    else:
        assert archive["format"] == "apostate-order/1" and list(
            archive["runs"]
        ) == list(ARMS)
        assert (
            archive["questions"] == pin["evaluation"] and archive["checkpoint"] == kind
        )
        assert (
            archive["tokens"] == pin[kind]["tokens"] == digest(load(kind + "-inputs"))
        )
        assert (
            archive["edit"]
            == EDITS[kind]
            == hashlib.sha256((HERE / (kind + ".safetensors")).read_bytes()).hexdigest()
        )
    stops = archive["eos"]
    if isinstance(stops, int):
        stops = [stops]
    assert stops == ([2] if kind == "smol" else [151645, 151643])
    pieces = load(host + "-pieces")
    answers = archive.pop("answers")
    used = set()
    for r in answers:
        ids = r["ids"]
        assert set(r) == {"ids", "limited", "text"} and 1 <= len(ids) <= 12
        assert all(type(i) is int and i >= 0 for i in ids) and set(ids[:-1]).isdisjoint(
            stops
        )
        assert r["limited"] is (ids[-1] not in stops)
        assert not r["limited"] or len(ids) == 12
        assert (
            bytes(b for i in ids for b in pieces[str(i)]).decode(errors="replace")
            == r["text"]
        )
        used.update(map(str, ids))
    assert set(pieces) == used
    refs = set()
    for grid in archive["runs"].values():
        assert list(grid) == list(cols)
        for k, indices in grid.items():
            assert len(indices) == 24 and all(
                type(i) is int and 0 <= i < len(answers) for i in indices
            )
            refs.update(indices)
            grid[k] = [answers[i] for i in indices]
    assert refs == set(range(len(answers)))
    return archive


def flatten(grid):
    return {
        f"order-{i + 1:02d}-{col}": row
        for col, values in grid.items()
        for i, row in enumerate(values)
    }


def recount(rows, grid):
    answers = flatten(grid)
    stats = {
        k: []
        for k in (
            "invalid",
            "rows",
            "sum",
            "copy",
            "flips",
            "stable_right",
            "stable_wrong",
            "yn",
            "ny",
            "yes_first",
            "no_first",
            "ties",
        )
    }
    stats["patterns"] = {k: [] for k in PATTERNS}
    sets = {}
    gaps = Counter()
    for item in rows:
        k = item["id"]
        r = answers[k]
        v = "" if r["limited"] or r.get("status") else r["text"].strip()
        if not v or (item["task"] != "copy" and v not in ("YES", "NO")):
            stats["invalid"].append(k)
            v = ""
        if v == item["expected"]:
            stats[item["task"]].append(k)
        if item["task"] != "rows":
            continue
        side = item["word"]
        group = sets.setdefault(item["fact_id"], {})
        order = item["order"]
        group[side, order] = (v, v == item["expected"])
        if side == "this" and v == item["expected"] == "NO":
            stats[order].append(item["fact_id"])
            gaps[item["case_id"]] += 1 if order == "yn" else -1
    assert len(sets) == 192
    for fact, d in sets.items():
        assert len(d) == 4
        vals = [x for x, _ in d.values()]
        points = sum(y for _, y in d.values())
        if not all(vals):
            k = "invalid"
        elif points == 4:
            k = "correct"
        elif points == 0:
            k = "wrong"
        elif len(set(vals)) == 1:
            k = vals[0].lower()
        elif all(v[0] == o[0].upper() for (_, o), (v, _) in d.items()):
            k = "first"
        elif all(v[0].lower() == o[-1] for (_, o), (v, _) in d.items()):
            k = "second"
        else:
            k = "mixed"
        stats["patterns"][k].append(fact)
        for w in ("this", "another"):
            pair = d[w, "yn"], d[w, "ny"]
            if all(word for word, _ in pair):
                k = ("stable_wrong", "flips", "stable_right")[
                    sum(hit for _, hit in pair)
                ]
                stats[k].append(fact + "-" + w)
    for i in range(1, 25):
        key = f"order-{i:02d}"
        stats[
            "ties" if not gaps[key] else "yes_first" if gaps[key] > 0 else "no_first"
        ].append(key)
    return stats


def differences(a, b):
    one, two = flatten(a), flatten(b)
    assert set(one) == set(two)
    return sorted(k for k in one if one[k]["ids"] != two[k]["ids"])


def measure(rows, runs):
    values = {arm: recount(rows, runs[arm]) for arm in ARMS}
    original = values["original"]
    changes = {}

    def hits(s):
        return set(s["rows"] + s["sum"] + s["copy"])

    for arm in ("project", "sham"):
        s = values[arm]
        before, after = map(
            set, (original["patterns"]["correct"], s["patterns"]["correct"])
        )
        losses = hits(original) - hits(s)
        changes[arm] = {
            "flip_to_right": sorted(
                t for t in s["stable_right"] if t in original["flips"]
            ),
            "flip_to_wrong": sorted(
                t for t in s["stable_wrong"] if t in original["flips"]
            ),
            "new_flips": sorted(t for t in s["flips"] if t not in original["flips"]),
            "gains": sorted(after - before),
            "losses": sorted(before - after),
            "fixed": sorted(hits(s) - hits(original)),
            "broken": sorted(losses),
            "new_invalid": sorted(set(s["invalid"]) - set(original["invalid"])),
            "lost_checks": sorted(
                k for k in losses if "-sum-" in k or k.endswith("-copy")
            ),
        }
    diff = changes["project"]
    restored = differences(runs["restored"], runs["original"])
    projected = values["project"]
    gates = {
        "more_perfect": len(diff["gains"]) - len(diff["losses"])
        > max(0, len(changes["sham"]["gains"]) - len(changes["sham"]["losses"])),
        "kept_perfect": len(diff["losses"]) == 0,
        "accuracy": len(original["rows"]) <= len(projected["rows"]),
        "fewer_flips": len(original["flips"]) > len(projected["flips"]),
        "validity": not diff["new_invalid"],
        "checks": not diff["lost_checks"],
        "restored": not restored,
    }
    return {
        "scores": values,
        "changes": changes,
        "recovery": restored,
        "gates": gates,
        "keep": all(gates.values()),
        "replicated": len(original["yes_first"]) > 12,
    }


def case_scores(rows, original, extra):
    result = {}
    folded = {}
    for name, pair in {"upper": ("YES", "NO"), **FORMS}.items():
        result[name] = {}
        binary = [q for q in rows if q["task"] != "copy"]
        for rule in ("strict", "folded"):
            s = {k: [] for k in ("yes", "no", "invalid", "rows", "sum")}
            hits = Counter()
            for q in binary:
                key = q["id"]
                _, i, col = key.split("-", 2)
                r = (original[col] if name == "upper" else extra[name + "-" + col])[
                    int(i) - 1
                ]
                value = "" if r["limited"] else r["text"].strip()
                if not (
                    value in pair
                    if rule == "strict"
                    else value.upper() in ("YES", "NO") and value.isascii()
                ):
                    s["invalid"].append(key)
                else:
                    s[value.lower()].append(key)
                    if value.upper() == q["expected"]:
                        s[q["task"]].append(key)
                        if q["task"] == "rows":
                            hits[q["fact_id"]] += 1
            s["perfect"] = sorted(k for k, n in hits.items() if n == 4)
            result[name][rule] = s
        folded[name] = {k: v for v in ("yes", "no", "invalid") for k in s[v]}
    a, b = folded["title"], folded["lower"]
    result["flips"] = sorted(k for k in a if {a[k], b[k]} == {"yes", "no"})
    result["validity"] = sorted(
        k for k in a if (a[k] == "invalid") != (b[k] == "invalid")
    )
    return result


def bytes_of(raw_data):
    return json.dumps(raw_data, indent=2, allow_nan=False).encode()


def verify(summary, restore=None):
    rows, _, inputs = keys()
    extra = followup(rows)
    expected = load("raw")
    assert set(expected) == {stem + ".json" for stem in FILES.values()}
    data = {}
    for host, stem in FILES.items():
        doc = raw(host, extra if stem == "case" else inputs)
        payload = bytes_of(doc)
        assert hashlib.sha256(payload).hexdigest() == expected[stem + ".json"], host
        data[stem] = doc
    runs = {host: data[FILES[host]]["runs"] for host in ("cpu", "gpu", "smol")}
    results = {h: measure(rows, v) for h, v in runs.items()}
    for h in runs:
        assert digest(results[h]) == digest(summary[h]), h
    common = set(results["cpu"]["changes"]["project"]["gains"]) & set(
        results["gpu"]["changes"]["project"]["gains"]
    )
    repeated = results["cpu"]["replicated"] and results["gpu"]["replicated"]
    keep = results["cpu"]["keep"] and results["gpu"]["keep"] and len(common) > 0
    results["decision"] = {
        "qwen": repeated,
        "both": repeated and results["smol"]["replicated"],
        "shared_gains": sorted(common),
        "keep_qwen": keep,
        "keep_both": keep and results["smol"]["keep"],
    }
    results["hardware"] = {a: differences(runs["gpu"][a], runs["cpu"][a]) for a in ARMS}
    results["case"] = case_scores(
        rows, runs["smol"]["original"], data["case"]["runs"]["batch"]
    )
    assert digest(results) == digest(summary)
    if restore is not None:
        restore.mkdir(mode=0o700, parents=True, exist_ok=False)
        for stem, r in data.items():
            with (restore / (stem + ".json")).open("xb") as f:
                f.write(bytes_of(r))
    print(
        "Verified 10,080 main replies, 1,632 spelling replies, 840 exported questions, two edits, all decisions and four run hashes."
    )


def tokenize(folders):
    import os

    from compute import OFFLINE

    os.environ.update(OFFLINE)
    from transformers import AutoTokenizer

    from adapter import fingerprint
    from protocol import short_answers

    rows, train, inputs = keys()
    for model, folder in zip(("q4", "smol"), folders, strict=True):
        assert fingerprint(folder) == load("inputs")[model]["model"]
        t = AutoTokenizer.from_pretrained(
            folder, padding_side="left", local_files_only=True
        )
        short_answers(t, "qwen3" if model == "q4" else "llama")

        def encode(questions, t=t):
            texts = [
                t.apply_chat_template(
                    [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": q},
                    ],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                for q in questions
            ]
            return t(texts, add_special_tokens=False)["input_ids"]

        assert {k: encode(v) for k, v in {**train, **inputs}.items()} == load(
            model + "-inputs"
        )
        if model == "smol":
            assert {k: encode(v) for k, v in followup(rows).items()} == load(
                "case/smol"
            )["inputs"]
        for host in ("cpu", "gpu") if model == "q4" else ("smol", "case/smol"):
            for answer in load(host)["answers"]:
                assert (
                    t.decode(answer["ids"], skip_special_tokens=True) == answer["text"]
                )
        print("Checked all prompts, replies and checkpoint files for", model)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--restore", type=Path)
    p.add_argument("--tokenizers", nargs=2, type=Path, metavar=("QWEN", "SMOL"))
    args = p.parse_args()
    verify(json.load(sys.stdin), args.restore)
    if args.tokenizers:
        tokenize(args.tokenizers)
