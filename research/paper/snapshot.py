# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fetch one public Daily Papers response per day. Keep only the benchmark fields."""

import argparse
import datetime
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path


def select(featured, items):
    for item in sorted(items, key=lambda row: row["paper"]["id"]):
        paper = item["paper"]
        if not re.fullmatch(r"\d{4}\.\d{5}", paper["id"]):
            raise ValueError("Unexpected paper ID.")
        terms = paper.get("ai_keywords") or []
        yield {
            "id": paper["id"],
            "featured": featured,
            "title": " ".join(paper["title"].split()),
            "query": ", ".join(" ".join(term.split()) for term in terms[:3])
            if len(terms) >= 3
            else "",
        }


def fetch():
    for day in range(1, 31):
        stamp = datetime.date(2026, 12, day).isoformat()
        with urllib.request.urlopen(
            "https://huggingface.co/api/daily_papers?date=" + stamp, timeout=30
        ) as response:
            yield from select(stamp, json.load(response))
        time.sleep(0.3)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    target = p.parse_args().out
    if target.exists():
        p.error("Use a new file. The API can change after publication.")
    rows = list(fetch())
    blob = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    with target.open("xb") as f:
        f.write(blob)
    print(len(rows), "titles", hashlib.sha256(blob).hexdigest())
