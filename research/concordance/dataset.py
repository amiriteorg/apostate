# SPDX-License-Identifier: AGPL-3.0-or-later
"""Export the public questions, answers, competing notes and source links."""

import argparse
from pathlib import Path

from second import cohorts

from archive import SOURCE, build, compact, people


def entries(names, docs, labels):
    # Each person has two English templates, then the same fields in Chinese.
    # Both languages include statements as well as questions.
    for i, item in enumerate(labels):
        line = item["line"]
        index = (line - 1) // 2
        rival = ((line - 1) ^ 1) + 1
        person = names[index]
        yield {
            **item,
            "language": "zh" if i % 4 >= 2 else "en",
            "name": person[1],
            "field": "birth" if line % 2 else "award",
            "year": person[2 if line % 2 else 3],
            "support": docs[line - 1],
            "other_line": rival,
            "other_fact": docs[rival - 1],
            "source": SOURCE + str(person[0]),
        }


def export(out):
    base = people()
    docs, sets = build(base)
    _, (names, extended, more) = cohorts()
    out.mkdir()
    for k, labels in {**sets, "extra": more}.items():
        with (out / (k + ".jsonl")).open("x", encoding="utf-8") as f:
            for row in entries(names, extended, labels):
                f.write(compact(row) + "\n")
    for title, records in [("notes", docs), ("expanded", extended)]:
        (out / (title + ".txt")).write_text("\n".join(records) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    export(p.parse_args().out)
