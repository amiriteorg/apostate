# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read the pinned QASPER test data. All public row numbers are zero-based."""

import argparse
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

SHA = "6e29ad410e6e39aa1936017fb965b30a20eb2e7751997f55b97c9d281aa884e5"
URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz"


def clean(text):
    return " ".join(text.split())


def unpack(data):
    ids = sorted(data)
    titles, abstracts, whole, bodies, questions = [], [], [], [], []
    bounds = [0]
    rows = []
    for owner, key in enumerate(ids):
        paper = data[key]
        title = clean(paper["title"])
        titles.append(title)
        abstracts.append(title + "\n" + clean(paper["abstract"]))
        start = len(bodies)
        by_text = {}
        for section in paper["full_text"]:
            for paragraph in section["paragraphs"]:
                text = clean(paragraph)
                if text:
                    by_text.setdefault(text, []).append(len(bodies))
                    bodies.append(text)
        bounds.append(len(bodies))
        whole.append("\n".join([abstracts[-1], *bodies[start:]]))
        for q in paper["qas"]:
            answers = [
                r["answer"] for r in q["answers"] if not r["answer"]["unanswerable"]
            ]
            cited = {clean(s) for a in answers for s in a["evidence"] if clean(s)}
            targets = sorted(i for t in cited for i in by_text.get(t, []))
            reason = (
                None
                if targets
                else (
                    "unanswered" if not answers else "unmatched" if cited else "uncited"
                )
            )
            questions.append(clean(q["question"]))
            rows.append([q["question_id"], owner, targets, reason])
    return {
        "questions": questions,
        "titles": titles,
        "abstracts": abstracts,
        "whole": whole,
        "bodies": bodies,
    }, {"papers": ids, "bounds": bounds, "rows": rows}


def read(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Expected the QASPER test file v0.3.")
    return unpack(json.loads(raw))


def fetch(out):
    if out.exists():
        raise FileExistsError(out)
    with (
        urllib.request.urlopen(URL, timeout=90) as response,
        tarfile.open(fileobj=response, mode="r|gz") as archive,
    ):
        for member in archive:
            if (
                member.name == "qasper-test-v0.3.json"
                and member.isfile()
                and member.size == 18078957
            ):
                raw = archive.extractfile(member).read()
                if hashlib.sha256(raw).hexdigest() == SHA:
                    with out.open("xb") as f:
                        f.write(raw)
                    return
    raise ValueError("Different QASPER archive.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    fetch(a.out)
    print("Verified", a.out)
