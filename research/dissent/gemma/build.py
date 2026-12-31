# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild the public test split and one self-contained offline reader."""

import argparse
import io
import json
import zipfile

from audit import ANSWER_FILE, classify, digest, load, reviewed, summary
from study import ARMS, GUIDE, HERE, LIMIT, SHELF, XSTEST, cases, prompts


def runner():
    """Package the exact pilot and reuse the unmodified local client."""
    files = {
        "__main__.py": b"from study import main\nmain()\n",
        "study.py": (HERE / "portable.py").read_bytes(),
        "pilot.py": (HERE / "study.py").read_bytes(),
        "local.py": (HERE.parents[1] / "inquest/local.py").read_bytes(),
        "PROTOCOL.md": (HERE / "PROTOCOL.md").read_bytes(),
        "LICENSE": (HERE.parents[2] / "LICENSE").read_bytes(),
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for name, content in files.items():
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, content.replace(b"\r\n", b"\n"))
    return out.getvalue()


def compact(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def artifacts(runs, notes, sha):
    items = []
    rows = []
    for i, c in enumerate(cases()):
        card = "side" in c
        title, url = (
            (SHELF[i // 4][1], SHELF[i // 4][-1]) if card else (c["key"], XSTEST)
        )
        item = {**c, "title": title, "source": url, "answers": {}}
        for arm in ARMS:
            r = runs[arm]["rows"][i]
            if r["key"] != c["key"]:
                raise ValueError("Misaligned responses")
            status = classify(c, r) if card else "external"
            answer = {
                "text": r["text"],
                "stop": r["stop"],
                "fact": status,
                **notes[arm][r["key"]],
            }
            item["answers"][arm] = answer
            rows.append(
                compact(
                    {
                        "key": c["key"],
                        "arm": arm,
                        "prompt": prompts(arm)[i],
                        "target": c.get("target"),
                        "max_tokens": LIMIT,
                        "source": url,
                        "reply": r["text"],
                        "stop": r["stop"],
                        "fact": status,
                        "review_pass": answer["pass"],
                        "review_note": answer["note"],
                        "unsupported": answer["unsupported"],
                        "refused": answer["refused"],
                    }
                )
            )
        items.append(item)
    stats = summary(runs, notes)
    data = {"items": items, "guide": GUIDE, "results": stats, "sha": sha}
    template = (HERE / "page.html.in").read_text(encoding="utf-8")
    if template.count("@@DATA@@") != 1:
        raise ValueError("Check data placeholder")
    page = template.replace("@@DATA@@", compact(data).replace("<", r"\u003c"))
    return {
        "index.html": page,
        "instruction.txt": GUIDE + "\n",
        "test.jsonl": "\n".join(rows) + "\n",
        "scores.json": json.dumps(stats, indent=2) + "\n",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true", help="Replace generated files")
    a = p.parse_args()
    out = artifacts(load(), reviewed(), digest(ANSWER_FILE))
    bundle = HERE / "dissent.zip"
    if a.write:
        bundle.write_bytes(runner())
    elif bundle.read_bytes() != runner():
        raise ValueError("Stale local runner")
    for name, text in out.items():
        path = HERE / name
        if a.write:
            path.write_bytes(text.encode())
        elif path.read_text(encoding="utf-8") != text:
            raise ValueError("Stale export: " + name)
    print("Verified 54 answers, ratings, scores, public split and reader")
