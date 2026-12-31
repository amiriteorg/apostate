# SPDX-License-Identifier: AGPL-3.0-or-later
"""Vigil. Check the saved experiment, rebuild both adapters or compare your local model."""

import argparse
import hashlib
import json
import struct
import sys
import zipfile
from pathlib import Path

import replay
import study
import transfer

ARCHIVE = getattr(globals().get("__loader__"), "archive", None)
if ARCHIVE:
    ROOT = zipfile.Path(ARCHIVE)
    study.HERE = ROOT
else:
    ROOT = study.HERE


def read(name):
    if ARCHIVE:
        return (ROOT / name).read_bytes()
    if name == "row.safetensors":
        return (ROOT / "adapter" / name).read_bytes()
    if name == "BASE-LICENSE":
        return (ROOT / "adapter/LICENSE").read_bytes()
    return (ROOT / name).read_bytes()


def prompt_digest():
    return hashlib.sha256(
        json.dumps([list(study.questions()), study.LIMIT]).encode()
    ).hexdigest()


def imported(rows):
    if not rows or not all(isinstance(r, dict) for r in rows):
        raise ValueError("Expected one JSON object per prompt")
    for field in ("model", "revision", "port", "questions"):
        if any(field in r for r in rows) and (
            not rows[0].get(field)
            or any(row.get(field) != rows[0][field] for row in rows)
        ):
            raise ValueError("Mixed or missing " + field)
    if "questions" in rows[0] and rows[0]["questions"] != prompt_digest():
        raise ValueError("Different prompts")
    study.evaluate(rows)
    return rows


def saved():
    if ARCHIVE:
        pins = json.loads(read("pins.json"))
        for name, value in pins.items():
            if (
                name
                in (
                    "paths.py",
                    "pairs.jsonl",
                    "study.py",
                    "transfer.py",
                    "PROTOCOL.md",
                )
                and transfer.sha(read(name)) != value
            ):
                raise ValueError("Changed " + name)
    else:
        import generate

        pins = generate.pin()
    return replay.read(read("run.jsonl"), pins)


def rebuild(dest):
    if not ARCHIVE:
        sys.path.insert(0, str(study.HERE.parent / "scruple"))
    import weights

    row = read("row.safetensors")
    if transfer.sha(row) != transfer.FILES["row.safetensors"]:
        raise ValueError("Unexpected learned vector")
    original = weights.export(struct.unpack("<5120f", row[-20480:]))
    if {k: transfer.sha(v) for k, v in original.items()} != transfer.FILES:
        raise ValueError("Different Scruple bytes")
    dest.mkdir()
    weights.write(dest / "scruple", original)
    moved = transfer.transfer(dest / "scruple")
    weights.write(dest / "vigil", moved)
    for folder in ("scruple", "vigil"):
        (dest / folder / "LICENSE").write_bytes(read("BASE-LICENSE"))
    return moved


def show(label, stats):
    for word, d in stats.items():
        print(
            f"{label} · {word}    {len(d['complete'])}/16 pairs    "
            f"{len(d['supported'])}/16 answered    {len(d['missing'])}/16 marked missing    "
            f"{len(d['withheld'])} withheld despite evidence    {len(d['incomplete'])} incomplete"
        )


def changes(old, new):
    a = study.evaluate(old)
    b = study.evaluate(new)
    before = {r["key"]: r for r in old}
    after = {r["key"]: r for r in new}
    for t in study.tasks():
        key = t["key"]
        if a[key] != b[key] or before[key]["text"] != after[key]["text"]:
            print(
                t["article"],
                t["word"],
                t["kind"],
                a[key],
                "->",
                b[key],
                ascii(before[key]["text"]),
                "->",
                ascii(after[key]["text"]),
            )


def own_text(ask, model, port, passage, question):
    if (
        not (
            1 <= port <= 65535
            and model.strip()
            and passage.strip()
            and question.strip()
        )
        or "<|" in passage + question
    ):
        raise ValueError("Check local model, port, passage and question")
    pair = {"passage": passage.strip(), "q": question.strip()}
    return {
        word: ask(model, port, study.prompt(pair, "q", word)) for word in study.WORDS
    }


def read_rows(p):
    return imported([json.loads(line) for line in p.read_bytes().splitlines()])


def main():
    if not ARCHIVE:
        sys.path.insert(0, str(study.HERE.parents[1] / "inquest"))
    import local

    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="action")
    local.configure(cmd)
    cmd.add_parser("export", help="Save 64 unlabelled prompts").add_argument(
        "output", type=Path
    )
    cmd.add_parser(
        "adapters", help="Rebuild the two PEFT adapters in a new directory"
    ).add_argument("output", type=Path)
    sp = cmd.add_parser("score", help="Score 64 saved replies without a network")
    sp.add_argument("replies", type=Path)
    sp.add_argument("--against", type=Path, help="Also score and compare a second file")
    sp.add_argument(
        "--changes",
        action="store_true",
        help="Show changes versus the comparison file or stock Qwen",
    )
    ap = cmd.add_parser("ask", help="Ask your own question with both wordings locally")
    ap.add_argument("model")
    ap.add_argument("passage", type=Path)
    ap.add_argument("question")
    ap.add_argument("--port", type=int, required=True)
    cmd.add_parser("changes", help="Show all changed text in the saved Qwen run")
    a = p.parse_args()
    try:
        if a.action == "ask":
            print(
                json.dumps(
                    own_text(
                        local.ask,
                        a.model,
                        a.port,
                        a.passage.read_text(encoding="utf-8"),
                        a.question,
                    ),
                    indent=2,
                    ensure_ascii=False,
                )
            )
        elif a.action == "local":
            show(a.model, local.collect(a.model, a.port, a.output, a.resume))
        elif a.action == "export":
            digest = prompt_digest()
            with a.output.open("x", encoding="utf-8", newline="\n") as f:
                for key, prompt in study.questions():
                    print(
                        json.dumps(
                            {
                                "key": key,
                                "prompt": prompt,
                                "max_tokens": study.LIMIT,
                                "questions": digest,
                            },
                            ensure_ascii=False,
                        ),
                        file=f,
                    )
        elif a.action == "adapters":
            files = rebuild(a.output)
            print("Created scruple/ and vigil/ under", a.output)
            print(
                "Vigil adapter SHA-256",
                transfer.sha(files["adapter_model.safetensors"]),
            )
        elif a.action == "score":
            rows = read_rows(a.replies)
            show(a.replies.name, study.score(rows)[0])
            if a.against or a.changes:
                other = read_rows(a.against) if a.against else saved()[0]["base"]
                show(a.against.name if a.against else "Qwen", study.score(other)[0])
                changes(other, rows)
        else:
            runs, logs, direct = saved()
            results = replay.report(runs, logs, direct)
            for name in study.MODELS:
                show(name, results["scores"][name])
                if name != "base" and a.action == "changes":
                    changes(runs["base"], runs[name])
            print(
                sum(direct.values()),
                "direct generations and",
                192 - sum(direct.values()),
                "unchanged greedy paths",
            )
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RuntimeError,
        AttributeError,
    ) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
