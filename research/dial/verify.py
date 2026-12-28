# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reconstruct the answer keys, paired changes and decision without lab imports."""

import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path

here = Path(__file__).parent
levels = ["25", "50", "75"]


def read(path):
    return json.loads(path.read_bytes())


def check_rows(rows):
    assert len(rows) == 40
    assert (
        hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
        == "e1ce47c9600404644277014e3918f5716317fcd841d64e0be435223fd1d8bfdd"
    )
    seen = set()
    for _, facts, claim, answer, _ in rows[8:]:
        value = tomllib.loads(facts.split("unspecified. ")[1]).get("n_trials")
        n = int(claim.removesuffix(".").split()[-1])
        greater = claim == f"The value of n_trials is greater than {n}."
        assert greater or claim == f"The value of n_trials is at most {n}."
        assert n in (49, 99, 149, 199) and value in (None, n - 1, n, n + 1)
        seen.add((n, greater, value))
        assert answer == (
            "UNKNOWN" if value is None else str((value > n) == greater).upper()
        )
    assert len(seen) == 32


def score(rows, arm):
    assert len(arm["replies"]) == 120
    correct = set()
    first = set()
    invalid = set()
    for i, answer in enumerate(arm["replies"], 1):
        key = rows[(i - 1) // 3][3]
        text = answer.upper().strip()
        if not re.fullmatch("(TRUE|FALSE|UNKNOWN)[!.]?", text):
            invalid.add(i)
        if text in {key, key + ".", key + "!"}:
            correct.add(i)
        if text.partition("\n")[0].strip() in {key, key + ".", key + "!"}:
            first.add(i)
    complete = {n for n in range(1, 41) if {3 * n - 2, 3 * n - 1, 3 * n} <= correct}
    return {"right": correct, "line": first, "invalid": invalid, "complete": complete}


def verify(report):
    if not __debug__:
        raise SystemExit("Run without -O so the checks are active.")
    rows = read(here / "cases.json")
    check_rows(rows)
    copies = []
    old = [read(here.parent / "review" / (g + ".json")) for g in ("selected", "rest")]
    possible = set(levels)
    familiar = set(range(1, 25))
    advance = set(levels)
    broken = []
    for host in ("cpu", "gpu"):
        run = read(here / (host + ".json"))
        copies.append(run["copies"])
        assert (
            run["questions"]
            == "bfe1d53607e0cfb765536acec7d95173bbc77e7ea4a35596fb5aa2bd338a6bd1"
        )
        assert run["host"] == host
        arms = run["arms"]
        assert set(arms) == {
            "original",
            "instruction",
            "zero",
            *levels,
            "100",
            "restored",
        }
        assert arms["zero"] == arms["original"] == arms["restored"]
        if host == "cpu":
            for key, prior in (("original", "before"), ("100", "after")):
                assert (
                    arms[key]["replies"][:24]
                    == old[0][prior][-12:] + old[1][prior][:12]
                )
        stats = {k: score(rows, a) for k, a in arms.items()}
        base = stats["original"]
        for k, metrics in stats.items():
            rebuilt = {m: sorted(s) for m, s in metrics.items()}
            for m in ("right", "line", "complete"):
                rebuilt[m + "_lost"] = sorted(base[m] - metrics[m])
                rebuilt[m + "_gained"] = sorted(metrics[m] - base[m])
            assert report["hosts"][host][k] == rebuilt
        broken.append(15 in (base["right"] - stats["100"]["right"]))
        required = (familiar & base["right"]) | {9, 10, 11, 15}
        for level in levels:
            if required - stats[level]["right"]:
                possible.discard(level)
            if (base["right"] - stats[level]["right"]) - familiar:
                advance.discard(level)
            counts = {k: sum(i >= 9 for i in v["complete"]) for k, v in stats.items()}
            if (
                counts[level] <= counts["original"]
                or counts[level] < counts["instruction"]
            ):
                advance.discard(level)
    assert copies[0] == copies[1]
    chosen = min(possible, key=int, default=None)
    assert report["chosen"] == chosen
    assert report["advance"] == (chosen in advance)
    assert report["replicated_loss"] == all(broken)


if __name__ == "__main__":
    verify(json.load(sys.stdin))
    print(
        "Independently checked 32 new keys, 1,920 replies, the strength choice and the decision."
    )
