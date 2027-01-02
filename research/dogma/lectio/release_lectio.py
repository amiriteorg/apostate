# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a deterministic offline kit without model weights."""

import argparse
import io
import zipfile

import bare_study
import budget_reader
import budget_study
import check_muse
import checkpoint_reader
import crosscheck_reader
import crosscheck_study
import element_reader
import element_study
import forms
import forms_reader
import forms_study
import pairs_study
import position
import position_reader
import ranking
import ranking_cache
import ranking_reader
import retention
import retention_reader
import retention_recheck
import retention_study
import run_lectio as cli
import show_lectio
import stability
import stability_reader
import verify_lectio
import wording_reader
from lectio import ARMS, HERE, check, ex, read

import checkpoints
import pairs
import pairs_reader
import wording


def archive(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        for name, value in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, value)
    return stream.getvalue()


def hashes(files):
    return ex.encode([{name: ex.sha(b) for name, b in sorted(files.items())}])


def build():
    report = verify_lectio.verify()
    pilot, details = check_muse.verify()
    budget, results = budget_study.verify()
    repeat = budget_study.verify(replication=True)
    tasks, report_forms = forms_study.verify()
    atoms, report_elements = element_study.verify()
    scenarios, report_pairs = pairs_study.verify()
    bare = bare_study.verify(scenarios, report_pairs)
    races, order = position.verify()
    questions, last = wording.verify()
    places, ranked = ranking.verify()
    records = ex.lines(read("results.jsonl"))
    src = {k: cli.asset(k) for k in cli.FILES}
    out = {
        "crosscheck.html": crosscheck_reader.page(*crosscheck_study.verify()),
        "checkpoints.html": checkpoint_reader.page(*checkpoints.verify()),
        "stability.html": stability_reader.page(*stability.verify()),
        "ranking.html": ranking_reader.page(
            places, ranking.ARMS, ranking.SEED, ranked, ranking_cache.verify(places)
        ),
        "wording.html": wording_reader.page(
            questions, wording.ARMS, wording.SEED, last
        ),
        "position.html": position_reader.page(races, ["ora"], position.SEED, order),
        "pairs.html": pairs_reader.page(
            scenarios, pairs.ARMS, pairs.SEED, report_pairs, bare
        ),
        "elements.html": element_reader.page(atoms, ["reply"], None, report_elements),
        "index.html": show_lectio.page(records, ARMS, report),
        "muse.html": show_lectio.page(pilot, ("muse", "iconoclast"), muse=details),
        "budget.html": budget_reader.page(
            budget, budget_study.PAIR, 101, results, repeat
        ),
        "forms.html": forms_reader.page(
            tasks, forms_study.PAIR, forms.SEED, report_forms
        ),
    }
    for seed, name in retention.STUDIES.items():
        rows, stats = retention_study.verify(seed)
        out[name + ".html"] = retention_reader.page(
            rows,
            ("muse", "iconoclast"),
            seed,
            stats,
            retention_recheck.verify(rows, seed),
        )
    out["manifest.json"] = hashes({**src, **out})
    out["lectio.zip"] = archive({**src, **out})
    own = {
        p.name: p.read_bytes()
        for p in HERE.iterdir()
        if p.suffix in (".py", ".md", ".in", ".jsonl", ".json")
        and p.name != "checksums.json"
    }
    out["checksums.json"] = hashes({**own, **out})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for name, value in build().items():
        if args.write:
            (HERE / name).write_bytes(value)
        else:
            check((HERE / name).read_bytes() == value, "Rebuild " + name)
    report = cli.verify()
    print(
        "Lectio regraded 240 answers across three requests and two models.",
        report["matched"],
        "of 40 replays matched. Pairs regraded 288 replies with",
        48 - len(report["pairs"]["replay_mismatches"]),
        "of 48 controls matched.",
    )
