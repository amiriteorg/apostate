# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare the frozen search rules with named records and a literal baseline."""

import argparse
import json
from pathlib import Path

from economics import expand, literal
from policy import accept, best, check_rank, same_name
from study import METHODS, verify

from archive import HERE, build, compact, digest, people


def cohorts():
    extra = json.loads((HERE / "economists.json").read_bytes())
    original = people()
    docs, labels = build(original)
    yield original, docs, labels["test"]
    yield original + extra, *expand(extra)


def count(rows, labels, rule, names, strict):
    accepted = []
    replaced = []
    for i, (r, q) in enumerate(zip(rows, labels, strict=True)):
        check_rank(r, 2 * len(names))
        line = q["line"]
        first = best(r)
        other = best(r, line)

        def allowed(candidate, query=q["query"]):
            return accept(candidate, rule) and (
                not strict or same_name(query, candidate["line"], names)
            )

        if first["line"] == line and allowed(first):
            accepted.append(i)
        if allowed(other):
            replaced.append(i)
    return {
        "hits": len(accepted),
        "unsupported": len(replaced),
        "paired": len(set(accepted) - set(replaced)),
    }


def lookup(docs, labels, names):
    index = dict(enumerate(docs, 1))
    hits = bad = both = 0
    for q in labels:
        line = q["line"]
        hit = literal(q["query"], index, names) == line
        note = index.pop(line)
        wrong = literal(q["query"], index, names) is not None
        index[line] = note
        hits += hit
        bad += wrong
        both += hit and not wrong
    return {"hits": hits, "unsupported": bad, "paired": both}


def summary(prior, new):
    a, b = cohorts()
    if (
        digest(b) != new["data"]
        or new["weights"] != prior["weights"]
        or set(new["runs"]) != set(METHODS)
    ):
        raise ValueError("Check second cohort.")
    result = {}
    for cohort, (names, docs, labels) in zip(("first", "second"), (a, b), strict=True):
        report = {"literal": lookup(docs, labels, names)}
        for key in METHODS:
            rule = prior["summary"][key]["rule"]
            ranks = (
                prior["runs"][key]["test"] if cohort == "first" else new["runs"][key]
            )
            for strict in (False, True):
                report[key + ("_name" if strict else "")] = count(
                    ranks, labels, rule, names, strict
                )
        result[cohort] = report
    return result


def generate(folder, cache, model, compact_path, out):
    import torch
    from capture import TARGET, parts, sha
    from fit import read, vectors
    from safetensors.torch import load_file
    from search import rankings

    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(2)
    prior = verify()
    if (
        sha(model / "model.safetensors") != prior["weights"]
        or sha(compact_path)
        != "fbdc953b9fa094add91aed9dc6e99aedd46a306f95c31e26d7ad97588573382c"
    ):
        raise ValueError("Check both models.")
    weights = load_file(model / "model.safetensors")
    proj = load_file(compact_path)["projection"]
    original, expanded = cohorts()
    _, docs, labels = expanded
    extra = docs[len(original[1]) :]
    saved = {}
    for split, records, qs in parts():
        data = read(cache, split, records, qs)
        for i, doc in enumerate(records):
            saved[doc] = [t[i] for t in data]
    tail = read(folder, "secondary", extra, labels)
    x, r, b = [
        torch.cat([torch.stack([saved[doc][i] for doc in original[1]]), v])
        for i, v in enumerate(tail)
    ]
    z = {
        "original": b,
        "compact": torch.nn.functional.normalize(b @ proj.T, dim=1),
        "trained": vectors(
            x, r, weights[TARGET].float(), weights["norm.weight"].float()
        ),
    }
    n = len(docs)
    new = {
        "data": digest(expanded),
        "weights": prior["weights"],
        "runs": {k: rankings(v[n:], v[:n]) for k, v in z.items()},
    }
    new["summary"] = summary(prior, new)
    with out.open("x", encoding="utf-8") as f:
        f.write(compact(new) + "\n")


def audit(path=HERE / "second.json"):
    data = json.loads(path.read_bytes())
    if data["summary"] != summary(verify(), data):
        raise ValueError("Changed second results.")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run", type=Path, nargs=3, metavar=("ADDITIONAL", "ORIGINAL", "MODEL")
    )
    p.add_argument(
        "--compact", type=Path, default=HERE.parent / "embed/embed-128.safetensors"
    )
    p.add_argument("--out", type=Path, default=HERE / "second.json")
    a = p.parse_args()
    if a.run:
        generate(*a.run, a.compact, a.out)
    for k, s in audit(a.out)["summary"].items():
        print(k)
        for name, value in s.items():
            print(name, value)
