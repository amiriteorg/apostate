# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a deterministic archive containing everything except model weights."""

import argparse
import io
import zipfile

import check_exam
import collect_exam as job
import examen as ex
import reader
import trial
from examen import HERE, check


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
    report = check_exam.verify()
    records = ex.lines(ex.read("results.jsonl"))
    balances = ex.lines(ex.read("balances.jsonl"))
    src = {
        k: trial.asset(k) for k in (*trial.LOCAL, *job.SHARED, "style.css", "COPYING")
    }
    out = {"index.html": reader.published(records, report, balances)}
    out["manifest.json"] = hashes({**src, **out})
    out["examen.zip"] = archive({**src, **out})
    own = {
        p.name: p.read_bytes()
        for p in HERE.iterdir()
        if p.suffix in (".py", ".md", ".in", ".jsonl", ".json")
        and p.name != "checksums.json"
    }
    out["checksums.json"] = hashes({**own, **out})
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    for name, value in build().items():
        if args.write:
            (HERE / name).write_bytes(value)
        else:
            check((HERE / name).read_bytes() == value, "Rebuild " + name)
    trial.verify()
    print(
        "Examen reproduced 40 pairs, four conditions, 80 switch-off checks and two sets of 20 balance comparisons."
    )
