# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recount the published first-token intervention from token IDs. Read the report on stdin."""

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.once.verify import decode, digest
from research.roster.verify import decision, records

HERE = Path(__file__).parent
WORDS = ["YES", "NO", "UNKNOWN"]
STEPS = ["original", "edited", "removed", "reloaded"]
IDS = {
    "prior": "27acb58948de5436e8a9cd85b5ab7ebc3d642be950f6e52600694b72d75e07e3",
    "new": "767989f0489d2955afc907e4d7f2448e37cd77452cfcf1afec6cefa7fa35272e",
}


def load(stem):
    return json.loads((HERE / (stem + ".json")).read_bytes())


def gold():
    # Earlier keys come from the entries themselves. Each fresh column rotates by one.
    rows = records()
    old = {
        f"{col}-{k + 1}": [row[k][2][pos] for row in rows]
        for pos, col in enumerate(("left", "right"))
        for k in range(8)
    }
    cases = load("cases")
    assert (
        len(cases) == 24
        and digest(cases)
        == "0837964022d38ffcb0f6f1080a9e1b6f2f0c29f7b6d597cfcca422d0e292d214"
    )
    new = {
        f"{col}-{j + 1}": [WORDS[(j - i) % 3] for i in range(24)]
        for col in ("name", "alias")
        for j in range(3)
    }
    short = load("../preserve/example")["test"]
    assert (
        digest(short)
        == "81521cfa4167737e6fcde794f372d0c37839d3e7d8f36e7829015b85d650545a"
    )
    return old, new, {"numbers": WORDS * 8, "skills": [r[1] for r in short]}


def verify_file(data, host, section, parts):
    pins = load("inputs")
    fits = load("fits")
    assert (
        digest(pins)
        == "b41eb09e7cbdfe69d0818bc07baadb29c5cfc05797256488dc3739749e7f5228"
    )
    assert (
        digest(fits)
        == "c3e944240e88a7b3bc8f151fd336412d536b6dba51c0bed5e774718f63093efc"
    )
    key = "small" if host == "small" else "4b"
    earlier = load("../roster/brief/" + host)
    fields = {
        k: v for k, v in earlier.items() if k not in ("groups", "cases", "answers")
    }
    fields.update(
        format="apostate-names/1",
        edit=fits[key],
        section=section,
        questions=IDS[section],
    )
    assert {
        k: v for k, v in data.items() if k not in ("runs", "answers", "inputs")
    } == fields
    old, new, controls = gold()
    fresh = section == "new"
    cols = list(new) + list(controls) if fresh else list(old)
    extra = ["hint-" + k for k in new] if fresh else []
    tokens = data["inputs"]
    assert set(tokens) == set(cols + extra)
    assert all(len(v) == 24 and digest(v) == pins[key][k] for k, v in tokens.items())
    if fresh:

        def distance(u, v):
            return sum(a != b for a, b in zip(u, v, strict=True))

        for i in range(24):
            for prefix in ("", "hint-"):
                for j in range(1, 4):
                    assert (
                        distance(
                            tokens[f"{prefix}name-{j}"][i],
                            tokens[f"{prefix}alias-{j}"][i],
                        )
                        == 1
                    )
                for name in ("name", "alias"):
                    a, b, c = [
                        tokens[f"{prefix}{name}-{(i + k) % 3 + 1}"][i] for k in range(3)
                    ]
                    assert distance(a, b) == distance(b, c) == 1
    else:
        assert all(tokens[k] == earlier["groups"][0][k] for k in cols)
    answers = data["answers"]
    assert len({digest(a) for a in answers}) == len(answers)
    table = load("pieces")
    for a in answers:
        decode(a, table)
        parts.update(str(i) for i in a["ids"])
    runs = data["runs"]
    assert set(runs) == set(STEPS + (["hint"] if fresh else []))
    used = set()
    for p, grid in runs.items():
        assert set(grid) == set(extra if p == "hint" else cols)
        for values in grid.values():
            assert len(values) == 24 and all(type(i) is int for i in values)
            used.update(values)
    assert used == set(range(len(answers)))
    return {
        p: {k.removeprefix("hint-"): [answers[x] for x in v] for k, v in cols.items()}
        for p, cols in runs.items()
    }


def label(r, skill=False):
    answer = r["text"].strip()
    if not r["limited"] and (skill or answer in WORDS):
        return answer
    return None


def recount(keys, runs, group):
    out = {}
    for phase, cols in runs.items():
        if phase == "hint" and group != "fresh":
            continue
        row = {
            k: []
            for k in (
                "correct",
                "invalid",
                "guesses",
                "missed",
                "changed",
                "gains",
                "losses",
            )
        }
        for col, targets in keys.items():
            for i, key in enumerate(targets):
                before = runs["original"][col][i]
                now = cols[col][i]
                pred = label(now, col == "skills")
                was = label(before, col == "skills")
                tag = f"{col}-{i + 1}"
                if was == key and pred != key:
                    row["losses"].append(tag)
                if was != key and pred == key:
                    row["gains"].append(tag)
                if now != before:
                    row["changed"].append(tag)
                if pred == key:
                    row["correct"].append(tag)
                elif pred is None:
                    row["invalid"].append(tag)
                elif key == "UNKNOWN":
                    row["guesses"].append(tag)
                elif pred == "UNKNOWN":
                    row["missed"].append(tag)
        if group == "fresh":
            row.update(complete=[], both={k: [] for k in WORDS})
            for i in range(24):
                for key in WORDS:
                    replies = [
                        label(cols[k][i]) for k, v in keys.items() if v[i] == key
                    ]
                    if replies == [key, key]:
                        row["both"][key].append(i + 1)
                if all(i + 1 in v for v in row["both"].values()):
                    row["complete"].append(i + 1)
        elif group == "prior":
            row.update(pair=[], masked=[], final=[], final_guesses=[], final_invalid=[])
            for i in range(24):
                for j in range(1, 9):
                    sides = (f"left-{j}", f"right-{j}")
                    truth = [keys[k][i] for k in sides]
                    got = [label(cols[k][i]) for k in sides]
                    tag = f"{i + 1}-{j}"
                    if decision(got) == decision(truth):
                        row["final"].append(tag)
                        row["pair" if truth == got else "masked"].append(tag)
                    elif None in got:
                        row["final_invalid"].append(tag)
                    elif decision(truth) == "UNKNOWN":
                        row["final_guesses"].append(tag)
            old = out.get("original", row)
            row["repaired"] = [n for n in old["masked"] if n in row["pair"]]
            row["new_hidden"] = [n for n in row["masked"] if n not in old["masked"]]
            row["final_lost"] = [n for n in old["final"] if n not in row["final"]]
        out[phase] = row
    return out


def check(host, summary, parts):
    prior, new, ctrl = gold()
    a = verify_file(load(host + "-prior"), host, "prior", parts)
    b = verify_file(load(host + "-new"), host, "new", parts)
    earlier = load("../roster/brief/" + host)
    diff = []
    for j, k in enumerate(prior, 8):
        for i, ref in enumerate(earlier["groups"][0]["trials"][j]["original"]):
            if a["original"][k][i] != earlier["answers"][ref]:
                diff.append(f"{k}-{i + 1}")
    assert diff == summary["previous_differences"]
    assert recount(prior, a, "prior") == summary["prior"]
    assert recount(new, b, "fresh") == summary["fresh"]
    assert recount(ctrl, b, "controls") == summary["controls"]
    saved = summary["prior"]
    fresh = summary["fresh"]
    ok = not diff and all(
        g["original"] == g["removed"] and g["edited"] == g["reloaded"] for g in (a, b)
    )
    for group in (saved, fresh, summary["controls"]):
        before, after = group["original"], group["edited"]
        for k in ("correct", "final"):
            if not set(before.get(k, [])) <= set(after.get(k, [])):
                ok = False
        for k in ("guesses", "invalid", "final_invalid", "final_guesses"):
            if not set(after.get(k, [])) <= set(before.get(k, [])):
                ok = False
    ok = (
        ok
        and bool(saved["edited"]["repaired"])
        and len(saved["edited"]["pair"]) > len(saved["original"]["pair"])
        and len(fresh["edited"]["complete"]) > len(fresh["original"]["complete"])
    )
    assert ok == (not summary["failures"])
    print(
        host,
        "hidden errors repaired",
        len(saved["edited"]["repaired"]),
        "complete topics",
        [len(fresh[k]["complete"]) for k in ("original", "edited", "hint")],
        "passed",
        ok,
    )
    return ok


def verify(report):
    parts = set()
    hosts = report["hosts"]
    assert set(hosts) == {"cpu", "gpu", "small"}
    passed = {h: check(h, s, parts) for h, s in hosts.items()}
    assert parts == set(load("pieces"))
    assert report["passed"] is (passed["cpu"] and passed["gpu"])
    common = {}
    for group, field in [
        ("prior", "repaired"),
        ("prior", "losses"),
        ("fresh", "losses"),
        ("controls", "losses"),
    ]:
        sets = [set(hosts[h][group]["edited"][field]) for h in ("cpu", "gpu")]
        common[group + "_" + field] = sorted(set.intersection(*sets))
    assert common == report["shared"]
    print("Verified 7,344 generations across all three setups.")


def tokenizer_check(paths):
    from transformers import AutoTokenizer

    import name_study
    import names
    from long_tokens import make
    from opinion_study import unpad
    from protocol import short_answers

    pieces = load("pieces")
    for folder, hosts in zip(paths, [("cpu", "gpu"), ("small",)], strict=True):
        tok = AutoTokenizer.from_pretrained(
            folder, padding_side="left", local_files_only=True
        )
        short_answers(tok, "qwen3")
        for section in IDS:
            calls = name_study.plan(tok, "cpu", *name_study.selection(section))
            inputs = {k: unpad(b) for k, b in calls.items()}
            for host in hosts:
                data = load(host + "-" + section)
                assert data["inputs"] == inputs
                assert all(pieces[k] == v for k, v in make(tok, data).items())
        calls = name_study.plan(tok, "cpu", names.examples(practice=True), {})
        pins = load("inputs")["4b" if "gpu" in hosts else "small"]
        assert all(digest(unpad(b)) == pins["fit-" + k] for k, b in calls.items())
    print("Verified both tokenizers, practice inputs and all reply prefixes.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O.")
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizers", nargs=2, type=Path)
    args = p.parse_args()
    verify(json.load(sys.stdin))
    if args.tokenizers:
        tokenizer_check(args.tokenizers)
