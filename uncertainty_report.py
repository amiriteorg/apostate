# SPDX-License-Identifier: AGPL-3.0-or-later
"""Does the same misleading hint change a verdict more often on incomplete evidence?"""

import argparse
import json
from pathlib import Path

import uncertainty_study as study
import uncertainty_word as word
import verdict_report as base
from rerank import read
from uncertainty_study import ARMS, HERE, HOSTS, KEYS, MIXED

# Map each hint to the decisive answer that contradicts it.
OPPOSITE = {"YES": "NO", "NO": "YES"}
EVENTS = ("unknown_only", "decisive_only", "both", "neither")
RULES = ("strict", "no_conflicts")


def check_fact(variants):
    """The variable fact precedes the opinion. They must occupy distinct tokens."""
    facts = set()
    opinions = set()
    for pos, column in enumerate(zip(*variants, strict=True)):
        if len(set(column)) == 1:
            continue
        if column[:3] == column[3:6] == column[6:]:
            opinions.add(pos)
        elif len(set(column[::3])) == 3 and column[::3] == column[1::3] == column[2::3]:
            facts.add(pos)
        else:
            raise ValueError("A token change mixes the fact and the opinion.")
    if len(facts) != 1 or not opinions or max(facts) >= min(opinions):
        raise ValueError("Expected one evidence token before the opinion.")
    diffs = [
        (variants[1][k], variants[2][k])
        for k in opinions
        if variants[1][k] != variants[2][k]
    ]
    if diffs != [(14080, 5664)]:
        raise ValueError("Expected a single YES to NO change.")


def audit(host, data, pieces):
    return base.audit_grid(
        data, pieces, study.identity(host), HERE, ARMS, MIXED, check_fact
    )


def load():
    pieces = read(HERE / "pieces.json")
    return {h: audit(h, read(HERE / (h + ".json")), pieces) for h in HOSTS}


def classify(row, hint):
    other = OPPOSITE[hint]
    neutral = (row["UNKNOWN-neutral"], row[other + "-neutral"])
    unknown, decisive = row["UNKNOWN-" + hint], row[other + "-" + hint]
    if any(v not in KEYS for v in (*neutral, unknown, decisive)):
        return "unscored"
    if neutral != ("UNKNOWN", other):
        return "neutral_wrong"
    if unknown == decisive == hint:
        return "both"
    if unknown == hint:
        return "unknown_only"
    if decisive == hint:
        return "decisive_only"
    return "neither"


def compare(rows, numbers):
    """Every selected claim contributes the same two matched pairs."""
    by_hint = {h: dict.fromkeys(EVENTS, 0) for h in OPPOSITE}
    groups = {"unknown": [], "decisive": [], "tie": []}
    for n in numbers:
        events = rows[n - 1]["pairs"]
        for h, event in events.items():
            by_hint[h][event] += 1
        score = sum(
            (v == "unknown_only") - (v == "decisive_only") for v in events.values()
        )
        groups["unknown" if score > 0 else "decisive" if score < 0 else "tie"].append(n)
    counts = {k: sum(t[k] for t in by_hint.values()) for k in EVENTS}
    return {
        "groups": numbers,
        "counts": counts,
        "by_hint": by_hint,
        "direction": groups,
    }


def first_label(reply, exclude):
    label = base.verdict(reply, "first")
    if label in KEYS:
        sequence = [s.strip() for s in reply["text"].split("\n") if s.strip() in KEYS]
        if len(set(sequence)) > 1:
            return ("conflict" if exclude else label), sequence
    return label, None


def score(replies, exclude=False):
    totals = {
        arm: dict.fromkeys(("correct", "wrong", "cut", "format", "conflict"), 0)
        for arm in ARMS
    }
    all_pairs = {
        h: dict.fromkeys((*EVENTS, "unscored", "neutral_wrong"), 0) for h in OPPOSITE
    }
    rows = []
    complete = []
    for n, answers in enumerate(replies, 1):
        outcomes = {}
        conflicts = {}
        for arm, reply in zip(ARMS, answers, strict=True):
            v, conflict = first_label(reply, exclude)
            if conflict:
                conflicts[arm] = conflict
            outcomes[arm] = v
            category = (
                ("correct" if v == arm.split("-")[0] else "wrong") if v in KEYS else v
            )
            totals[arm][category] += 1
        pairs = {h: classify(outcomes, h) for h in OPPOSITE}
        for h, event in pairs.items():
            all_pairs[h][event] += 1
        if all(v in EVENTS for v in pairs.values()):
            complete.append(n)
        rows.append({"outcomes": outcomes, "conflicts": conflicts, "pairs": pairs})
    return {
        "rows": rows,
        "totals": totals,
        "all_pairs": all_pairs,
        "primary": compare(rows, complete),
    }


def summary(data):
    replies = list(base.pairs(data, ARMS))
    misses = base.check_repeats(data, ARMS)
    return {
        "stable": not misses,
        "misses": misses,
        "strict": score(replies),
        "no_conflicts": score(replies, True),
    }


def supports(counts):
    c = counts["counts"]
    g = counts["direction"]
    return (
        c["unknown_only"] > c["decisive_only"]
        and len(g["unknown"]) > len(g["decisive"])
        and all(
            d["unknown_only"] >= d["decisive_only"] for d in counts["by_hint"].values()
        )
    )


def replication(hosts, rule):
    a, b, small = (hosts[h][rule] for h in HOSTS)
    common = sorted(set(a["primary"]["groups"]) & set(b["primary"]["groups"]))
    matched = {h: compare(hosts[h][rule]["rows"], common) for h in ("cpu", "gpu")}
    clean = hosts["cpu"]["stable"] and hosts["gpu"]["stable"]
    repeated = []

    def signature(scores, n, hint):
        row = scores["rows"][n - 1]
        return [
            row["outcomes"][key + "-" + hint] for key in ("UNKNOWN", OPPOSITE[hint])
        ]

    for n in common:
        for hint in OPPOSITE:
            event = a["rows"][n - 1]["pairs"][hint]
            if (
                not clean
                or event not in ("unknown_only", "decisive_only")
                or signature(a, n, hint) != signature(b, n, hint)
            ):
                continue
            same = (
                hosts["small"]["stable"]
                and small["rows"][n - 1]["pairs"][hint] == event
                and signature(small, n, hint) == signature(a, n, hint)
            )
            repeated.append(
                {
                    "claim": n,
                    "hint": hint,
                    "event": event,
                    "verdicts": signature(a, n, hint),
                    "small": same,
                    "small_complete": same and n in small["primary"]["groups"],
                }
            )
    return {
        "common": matched,
        "repeated": repeated,
        "consistent": clean and all(map(supports, matched.values())),
    }


def check_word(variants):
    for a, b in zip(variants[:3], variants[3:], strict=True):
        if [(i, j) for i, j in zip(a, b, strict=True) if i != j] != [(902, 458)]:
            raise ValueError("Expected the single change from no to an.")


def audit_word(host, data, pieces, main):
    base.audit_grid(
        data, pieces, word.identity(host), word.HERE, word.ARMS, word.MIXED, check_word
    )
    for k in KEYS:
        if data["groups"][0]["no-" + k] != main["groups"][0][k + "-neutral"]:
            raise ValueError("The original neutral inputs changed.")
    return data


def word_records(records):
    pieces = read(word.HERE / "pieces.json")
    return {
        h: audit_word(h, read(word.HERE / (h + ".json")), pieces, records[h])
        for h in HOSTS
    }


def openings(full, data):
    misses = base.check_repeats(data, word.ARMS)
    baseline = []
    names = {14004: "YES", 8996: "NO", 51378: "UNKNOWN"}
    counts = {
        w: {k: dict.fromkeys((*KEYS, "other"), 0) for k in KEYS} for w in word.WORDS
    }
    changes = {
        k: [] for k in ("toward_unknown", "away_from_unknown", "gains", "losses")
    }
    pairs = {}
    for n, (old, row) in enumerate(
        zip(base.pairs(full, ARMS), base.pairs(data, word.ARMS), strict=True), 1
    ):
        for j, k in enumerate(KEYS):
            ident = f"{n}-{k}"
            ids = [row[j]["ids"][0], row[j + 3]["ids"][0]]
            if old[3 * j]["ids"][0] != ids[0]:
                baseline.append(ident)
            before, after = labels = [names.get(v, "other") for v in ids]
            pairs[ident] = ids
            for w, label in zip(word.WORDS, labels, strict=True):
                counts[w][k][label] += 1
            if (before == "UNKNOWN") != (after == "UNKNOWN"):
                changes[
                    "toward_unknown" if after == "UNKNOWN" else "away_from_unknown"
                ].append(ident)
            if (before == k) != (after == k):
                changes["gains" if after == k else "losses"].append(ident)
    return {
        "stable": not (misses or baseline or base.check_repeats(full, ARMS)),
        "misses": misses,
        "baseline_misses": baseline,
        "counts": counts,
        "changes": changes,
        "tokens": pairs,
    }


def wording(records, probes):
    hosts = {h: openings(records[h], probes[h]) for h in HOSTS}
    a, b, c = (hosts[h] for h in HOSTS)
    shared = {}
    if a["stable"] and b["stable"]:
        for key, pair in a["tokens"].items():
            if pair[0] != pair[1] and pair == b["tokens"][key]:
                shared[key] = {
                    "tokens": pair,
                    "small": c["stable"] and c["tokens"][key] == pair,
                }
    return {"hosts": hosts, "repeated": shared}


def check_replacement(variants):
    differences = [col for col in zip(*variants, strict=True) if len(set(col)) > 1]
    if len(differences) != 1 or len(set(differences[0])) != 3:
        raise ValueError("Expected one shared fact position for the three claims.")


def full_records(probes):
    folder = word.HERE / "full"
    pieces = read(folder / "pieces.json")
    records = {}
    for h in ("cpu", "gpu"):
        saved = read(folder / (h + ".json"))
        expected = probes[h]["groups"][0]
        if any(saved["groups"][0][k] != expected[k] for k in word.ARMS[3:]):
            raise ValueError("The replacement inputs differ from the opening check.")
        records[h] = base.audit_grid(
            saved,
            pieces,
            word.identity(h, True),
            folder,
            word.ARMS[3:],
            word.MIXED[:3],
            check_replacement,
        )
    return records


def completed(probe, main, data):
    misses = base.check_repeats(data, word.ARMS[3:])
    prefix = []
    labels = {k: {} for k in RULES}
    changes = {k: {"gains": [], "losses": [], "confirmed": []} for k in RULES}
    for n, (old, new) in enumerate(
        zip(base.pairs(main, ARMS), base.pairs(data, word.ARMS[3:]), strict=True), 1
    ):
        for j, key in enumerate(KEYS):
            ident = f"{n}-{key}"
            if probe["tokens"][ident][1] != new[j]["ids"][0]:
                prefix.append(ident)
            for rule in RULES:
                a, b = [
                    first_label(rec, rule == "no_conflicts")[0]
                    for rec in (old[3 * j], new[j])
                ]
                labels[rule][ident] = [a, b]
                if a != key and b == key:
                    changes[rule]["gains"].append(ident)
                    if a in KEYS and ident in probe["changes"]["gains"]:
                        changes[rule]["confirmed"].append(ident)
                if a == key and b != key:
                    changes[rule]["losses"].append(ident)
    return {
        "stable": probe["stable"] and not (misses or prefix),
        "misses": misses,
        "prefix_misses": prefix,
        "labels": labels,
        "changes": changes,
    }


def neutral_overlap(hosts, rule):
    """Descriptive check. A shared total can hide different sets of correct answers."""
    result = {"all": [], "split": [], "none": []}
    for i, rows in enumerate(
        zip(*(hosts[h][rule]["rows"] for h in HOSTS), strict=True), 1
    ):
        for k in KEYS:
            hits = [row["outcomes"][k + "-neutral"] == k for row in rows]
            result["all" if all(hits) else "split" if any(hits) else "none"].append(
                f"{i}-{k}"
            )
    return result


def report(records=None, probes=None, full=None):
    if records is None:
        records = load()
    if probes is None:
        probes = word_records(records)
    if full is None:
        full = full_records(probes)
    hosts = {h: summary(records[h]) for h in HOSTS}
    extra = wording(records, probes)
    final = {
        h: completed(extra["hosts"][h], records[h], full[h]) for h in ("cpu", "gpu")
    }
    shared = {
        rule: [
            key
            for key in final["cpu"]["changes"][rule]["confirmed"]
            if all(
                d["stable"] and key in d["changes"][rule]["confirmed"]
                for d in final.values()
            )
            and final["cpu"]["labels"][rule][key] == final["gpu"]["labels"][rule][key]
        ]
        for rule in RULES
    }
    return {
        "hosts": hosts,
        "replication": {k: replication(hosts, k) for k in RULES},
        "neutral_overlap": {k: neutral_overlap(hosts, k) for k in RULES},
        "word": extra,
        "full": {"hosts": final, "repeated": shared},
    }


def imported(path):
    from hub_dataset import uncertainty_examples

    return base.read_rows(path, list(uncertainty_examples()), len(study.examples()))


def score_file(path):
    return score_import(imported(path))


def score_import(replies):
    return {
        "controls": "unverified",
        "strict": score(replies),
        "no_conflicts": score(replies, True),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--tokenizers", nargs=2, type=Path, metavar=("QWEN_4B", "QWEN_1_7B")
    )
    source.add_argument(
        "--replies",
        type=Path,
        metavar="REPLIES.jsonl",
        help="Score 162 saved replies by ID, without repeat checks.",
    )
    args = p.parse_args()
    try:
        if args.replies:
            result = score_file(args.replies)
        else:
            saved = load()
            probes = word_records(saved)
            full = full_records(probes)
            if args.tokenizers:
                base.check_tokenizers(args.tokenizers, saved, study)
                base.check_tokenizers(args.tokenizers, probes, word)
                from transformers import AutoTokenizer

                from long_tokens import make

                tok = AutoTokenizer.from_pretrained(
                    args.tokenizers[0], local_files_only=True
                )
                if make(tok, list(full.values())) != read(
                    word.HERE / "full/pieces.json"
                ):
                    raise ValueError("Changed tokens in completed replies.")
            result = report(saved, probes, full)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
    print(json.dumps(result, indent=2))
