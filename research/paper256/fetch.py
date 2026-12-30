# SPDX-License-Identifier: AGPL-3.0-or-later
"""Collect the earlier Daily Papers metadata for the larger fit, one response per date."""

import datetime
import json
import re
import sys
import time
import urllib.request
from pathlib import Path


def select(item):
    p = item["paper"]
    terms = p.get("ai_keywords") or []
    if len(terms) < 3 or not re.fullmatch(r"\d{4}\.\d{5}", p["id"]):
        return None
    title = " ".join(p["title"].split())
    keywords = [" ".join(t.split()) for t in terms[:3]]
    if not title or not all(keywords):
        return None
    return {"id": p["id"], "title": title, "query": ", ".join(keywords)}


def collect(folder):
    folder.mkdir(exist_ok=True, parents=True)
    date = datetime.date(2026, 6, 1)
    while date < datetime.date(2026, 12, 1):
        day = date.isoformat()
        date += datetime.timedelta(days=1)
        file = folder / (day + ".json")
        if file.exists():
            json.loads(file.read_bytes())
            continue
        url = "https://huggingface.co/api/daily_papers?date=" + day
        for delay in (1, 5, 20, None):
            try:
                with urllib.request.urlopen(url, timeout=30) as response:
                    items = json.load(response)
                break
            except (OSError, ValueError):
                if delay is None:
                    raise
                time.sleep(delay)
        rows = [r for item in items if (r := select(item))]
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        tmp.replace(file)
        if date.day in (1, 15):
            print(day, len(rows), flush=True)
        time.sleep(0.4)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
