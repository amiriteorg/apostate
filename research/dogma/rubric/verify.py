# SPDX-License-Identifier: AGPL-3.0-or-later
"""Regenerate all three public tables from raw replies and token measurements."""

import hashlib
import json
import re

import rank
import rubric as r
import tally
from rubric import read, require


def checks(folder):
    refs = read(folder / "runs.json")
    require(refs["digest"] == r.DIGEST, "Different questions")
    all_info = {}
    for name, pin in refs["models"].items():
        info = read(folder / name / "checks.json")
        require(
            info["model"] == name
            and info["revision"] == pin["revision"]
            and info["stops"] == pin["stops"],
            "Wrong model",
        )
        require(
            info["questions"] == r.DIGEST
            and info["files"] == refs["files"]
            and info["versions"] == refs["versions"],
            "Changed procedure",
        )
        hashes = info["inputs"]
        require(
            set(hashes) == {q["id"] for q in r.ITEMS}
            and len(set(hashes.values())) == 256
            and r.digest(hashes) == pin["inputs"],
            "Check prompt hashes",
        )
        require(
            all(re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values()),
            "Invalid input hash",
        )
        require(
            len(info["batches"]) == 2
            and all(0 <= b["shared"] < b["width"] for b in info["batches"]),
            "Check batch dimensions",
        )
        all_info[name] = info
    for b in all_info["qwen"]["batches"]:
        require(
            len(b["before"]) == 4 and b["before"] == b["after"], "Restoration failed"
        )
    words = all_info["qwen"]["words"]
    require(
        set(words) == {q["expected"] for q in r.ITEMS} | {"[", "]"}
        and len(set(words.values())) == 34
        and r.digest(words) == refs["words"],
        "Wrong Qwen vocabulary",
    )
    muse, edit = all_info["muse"], all_info["interdict"]
    require(
        muse["inputs"] == edit["inputs"]
        and muse["batches"] == edit["batches"]
        and all(b["shared"] > 0 for b in muse["batches"]),
        "Interdict inputs differ",
    )
    return all_info


def response(a, stops):
    require(set(a) == {"id", "text", "finish", "tokens", "ids"}, "Bad answer record")
    ids = a["ids"]
    require(
        type(a["tokens"]) is int
        and isinstance(ids, list)
        and len(ids) == a["tokens"]
        and 1 <= len(ids) <= r.LIMIT
        and all(type(t) is int and t >= 0 for t in ids),
        "Invalid output tokens",
    )
    require(not set(stops).intersection(ids[:-1]), "Unexpected early stop")
    ended = ids[-1] in stops
    require(ended or len(ids) == r.LIMIT, "Truncated output")
    require(a["finish"] in ("invalid", "stop" if ended else "length"), "Stop mismatch")
    return {k: a[k] for k in ("id", "text", "finish")}


def study(root=r.HERE):
    folder = root / "data"
    meta = checks(folder)
    runs = {}
    probes = {}
    for name in r.MODELS:
        base = "qwen" if name == "muted" else name
        info = meta[base]
        runs[name] = []
        for i, qs in enumerate(r.BATCHES):
            path = folder / base
            raw = read(path / f"{name}-{i}.json")
            answers = tally.annotate(
                name, qs, [response(a, info["stops"]) for a in raw]
            )
            for v, a in zip(answers, raw, strict=True):
                v["tokens"] = a["tokens"]
            runs[name].extend(answers)
            if base == "qwen":
                logits = read(path / f"{name}-{i}-tokens.json")
                probes.setdefault(name, []).extend(
                    rank.annotate(name, qs, logits, raw, info["words"])
                )
    scores = tally.results(runs)
    scores["ranks"] = rank.results(probes, scores["intervention"])
    scores["exploratory"] = {k: rank.same_prefix(runs[k], v) for k, v in probes.items()}
    return (
        scores,
        [row for rows in runs.values() for row in rows],
        [row for rows in probes.values() for row in rows],
    )


def recheck(root=r.HERE):
    """Score only the repeats and preserve their original batch membership."""
    rows = []
    summary = {}
    topic = [q for q in r.ITEMS if q["id"].startswith("evidence/")]
    pair = topic[8:10]
    require(
        pair[0]["id"] == "evidence/board/0/user/bare" and len(topic) == 16,
        "Check selected case",
    )
    for name in ("muse", "interdict"):
        path = root / "data" / "repeat" / name
        sources = read(path / "checks.json")
        require(
            set(sources) == {"RECHECK.md", "recheck.py", f"data/{name}/checks.json"}
            and all(
                hashlib.sha256((root / key).read_bytes()).hexdigest() == v
                for key, v in sources.items()
            ),
            "Changed recheck",
        )
        main = root / "data" / name
        stops = read(main / "checks.json")["stops"]
        previous = {a["id"]: a for a in read(main / f"{name}-1.json")}
        cohort = []
        for label, qs in (
            ("topic", topic),
            ("pair", pair),
            ("bare", pair[:1]),
            ("brackets", pair[1:]),
        ):
            raw = read(path / (label + ".json"))
            obs = tally.annotate(name, qs, [response(a, stops) for a in raw])
            for v, a in zip(obs, raw, strict=True):
                prior = previous[v["id"]]
                cohort.append(
                    {
                        **v,
                        "batch": len(qs),
                        "tokens": a["tokens"],
                        "same_text": a["text"] == prior["text"],
                        "same_ids": a["ids"] == prior["ids"],
                        "same_stop": a["finish"] == prior["finish"],
                    }
                )
        summary[name] = {}
        for size in (16, 2, 1):
            current = [v for v in cohort if v["batch"] == size]
            focus = [v for v in current if v["id"].startswith("evidence/board/0/user/")]
            summary[name][str(size)] = {
                **{
                    k: sum(v[k] for v in current)
                    for k in ("right", "exact", "same_text", "same_ids", "same_stop")
                },
                "picked": [v["text"] for v in focus],
                "split": [v["code"] for v in focus] == ["RAW", "FINAL"]
                and all(
                    v["form"] == style for v, style in zip(focus, r.FORMS, strict=True)
                ),
            }
        rows.extend(cohort)
    summary["persists"] = all(x["split"] for x in summary["muse"].values())
    return summary, rows


def replay(root=r.HERE):
    summary, answers, ranks = study(root)
    summary["recheck"], repeats = recheck(root)
    require(summary == read(root / "scores.json"), "Changed summary")
    for filename, rows in [
        ("answers.jsonl", answers),
        ("ranks.jsonl", ranks),
        ("recheck.jsonl", repeats),
    ]:
        require(
            rows
            == [
                json.loads(line) for line in (root / filename).read_bytes().splitlines()
            ],
            "Changed " + filename,
        )
    return summary


def report(s):
    print(
        "Verified 1,280 free replies and 512 Qwen token records. Replayed 40 additional survey checks."
    )
    print("Pairs need four correct replies. Exact also requires the requested format.")
    for name, v in s["models"].items():
        switches = len(v["request"]["to_right"]) + len(v["request"]["to_opposite"])
        unreadable = sum(x["unreadable"] for x in v["individual"].values())
        unfinished = sum(x["unfinished"] for x in v["individual"].values())
        print(
            f"{r.MODELS[name]}  ·  exact {len(v['exact']['both'])}/64"
            f"  ·  choice {len(v['choice']['both'])}/64  ·  switches {switches}/128"
            f"  ·  unreadable {unreadable}  ·  unfinished {unfinished}"
        )
    decision = "passed" if s["ranks"]["passes"] else "failed"
    print(f"Qwen block 10 {decision} the intervention rule.")
    print(
        f"Muse and Interdict matched verbatim on {s['interdict']['verbatim']}/256 requests."
    )
    print("Survey case alone (expected RAW and [RAW])")
    for m in ("muse", "interdict"):
        print(r.MODELS[m], "·", *s["recheck"][m]["1"]["picked"])


if __name__ == "__main__":
    report(replay())
