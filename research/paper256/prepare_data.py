# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a deduplicated fit set without consulting test performance."""

import argparse
import datetime
import hashlib
import json
from pathlib import Path

from lit import documents, questions

DEC = "9408deb09311d17173ed267e21aaf88522424af81fcc18c4977cdc8a48227c24"


def key(value):
    return "".join(c for c in value.casefold() if c.isalnum())


def select(folder, dec, lit):
    if hashlib.sha256(dec.read_bytes()).hexdigest() != DEC:
        raise ValueError("Use the original paper list.")
    reference = [json.loads(line) for line in dec.read_bytes().splitlines()]
    seen = {k: {key(r[k]) for r in reference} for k in ("id", "title", "query")}
    blocked_titles = {key(title) for _, title in documents(lit)}
    blocked_queries = {key(query) for _, query, _, _ in questions(lit)}
    for k, blocked in [("title", blocked_titles), ("query", blocked_queries)]:
        if any(
            r["query"] and r["featured"] < "2026-12-23" and key(r[k]) in blocked
            for r in reference
        ):
            raise ValueError("Overlap with December development data.")
        seen[k].update(blocked)
    date = datetime.date(2026, 6, 1)
    while date < datetime.date(2026, 12, 1):
        stamp = date.isoformat()
        date += datetime.timedelta(days=1)
        items = json.loads((folder / (stamp + ".json")).read_bytes())
        for row in sorted(items, key=lambda r: r["id"]):
            if any(not key(row[k]) or key(row[k]) in seen[k] for k in seen):
                continue
            for k, values in seen.items():
                values.add(key(row[k]))
            yield {**row, "featured": stamp}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("earlier", "december", "lit", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    rows = list(select(a.earlier, a.december, a.lit))
    print(
        len(rows),
        max(len(r["query"]) for r in rows),
        max(len(r["title"]) for r in rows),
    )
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    with a.out.open("xb") as f:
        f.write(data)
    print(hashlib.sha256(data).hexdigest())
