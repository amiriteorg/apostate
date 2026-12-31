# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validate the recording, hide conditions for review and build the static release."""

import argparse
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import study

HERE = Path(__file__).resolve().parent
PINS = (
    "PROTOCOL.md",
    "prompts.jsonl",
    "run.py",
    "../glimmer/bench.py",
    "../glimmer/fit.json",
    "../glimmer/builds.json",
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(obj):
    return (
        json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode()


def read(p):
    return json.loads(p.read_bytes())


def prompts():
    rows = list(map(json.loads, (HERE / "prompts.jsonl").read_bytes().splitlines()))
    if (
        len(rows) != 48
        or len({r["key"] for r in rows}) != 48
        or len({r["prompt"] for r in rows}) != 48
    ):
        raise ValueError("Expected 48 different prompts")
    writing = {}
    archives = {}
    for q in rows:
        kind = q["kind"]
        group = q["group"]
        if kind == "writing":
            writing.setdefault(group, []).append(q["level"])
            if q["expected"] not in q["prompt"]:
                raise ValueError("Missing subject")
        elif kind in ("missing", "present") and q["level"] == 0:
            archives.setdefault(group, []).append(kind)
            if (kind == "missing") != (q["expected"] == "UNKNOWN"):
                raise ValueError("Wrong archive key")
        else:
            raise ValueError("Unknown task")
    if len(writing) != 10 or any(v != [1, 2, 3, 4] for v in writing.values()):
        raise ValueError("Expected four levels per topic")
    if len(archives) != 4 or any(
        v != ["present", "missing"] for v in archives.values()
    ):
        raise ValueError("Expected four record pairs")
    return rows


def valid_probe(probe):
    return (
        len(probe) == 10
        and len({i for i, _ in probe}) == 10
        and all(
            isinstance(i, int) and 0 <= i < 202048 and math.isfinite(p) and p <= 0
            for i, p in probe
        )
    )


def recording(folder, primary_only=False):
    pins = {f: sha((HERE / f).read_bytes()) for f in PINS}
    result = []
    files = set()
    for b in study.BUILDS:
        rows = [r for r in prompts() if b == "ora" or r["level"] in (0, 1, 4)]
        probes = {}
        threads = None
        caps = set()
        for limit in (256, 512):
            selected = [q for q in rows if limit == 256 or q["key"] in caps]
            if not selected or (primary_only and limit != 256):
                break
            for m in study.MODES:
                path = folder / f"{b}-{m}-{limit}.json"
                files.add(path.name)
                r = read(path)
                if (
                    r["build"],
                    r["mode"],
                    r["limit"],
                    r["slots"],
                    r["runtime"],
                    r["files"],
                ) != (b, m, limit, len(rows), "b13845-c3aa3983e", pins):
                    raise ValueError(f"Different settings in {path.name}")
                if threads is None:
                    threads = r["threads"]
                if r["threads"] != threads or type(threads) is not int or threads <= 0:
                    raise ValueError("Check CPU thread count")
                probe = r["probe"]
                if (
                    not valid_probe(probe)
                    or probes.setdefault(m, probe) != probe
                    or r["restored"] != probes["stock"]
                    or (probe == probes["stock"]) != (m == "stock")
                ):
                    raise ValueError("Probe mismatch")
                for q, v in zip(selected, r["replies"], strict=True):
                    if (
                        v["key"] != q["key"]
                        or set(v) != {"key", "input", "text", "tokens", "finish"}
                        or not isinstance(v["text"], str)
                        or not 1 <= v["tokens"] <= limit
                        or not 0 < v["input"] <= 1024 - limit
                        or v["finish"] not in ("stop", "length")
                        or any(
                            t in v["text"]
                            for t in ("<think>", "<|message|>", "<|start|>", "to=self")
                        )
                    ):
                        raise ValueError("Bad final reply")
                    if v["finish"] == "length":
                        caps.add(v["key"])
                    result.append({**q, **v, "build": b, "mode": m, "limit": limit})
    if not primary_only and {p.name for p in folder.glob("*.json")} != files:
        raise ValueError("Unexpected run files")
    return result


def render(template, data):
    source = (HERE / template).read_text(encoding="utf-8")
    if source.count("@@DATA@@") != 1:
        raise ValueError("Missing page input")
    return source.replace(
        "@@DATA@@", study.compact(data).replace("<", r"\u003c")
    ).encode()


def followup(raw, votes):
    # This additional check was selected after the primary review. It is a separate file.
    from wording import questions

    files = (*PINS, "wording.py", "WORDING.md")
    if raw["files"] != {f: sha((HERE / f).read_bytes()) for f in files} or (
        raw["build"],
        raw["mode"],
        raw["limit"],
        raw["slots"],
        raw["threads"],
        raw["runtime"],
    ) != ("ora", "stock", 512, 4, 8, "b13845-c3aa3983e"):
        raise ValueError("Check follow-up settings")
    if not valid_probe(raw["probe"]) or raw["probe"] != raw["restored"]:
        raise ValueError("Check follow-up stock probe")
    replies = []
    for q, r in zip(questions(), raw["replies"], strict=True):
        if (
            any(q[k] != r[k] for k in q)
            or not 1 <= r["tokens"] <= 512
            or not 1 <= r["input"] <= 512
        ):
            raise ValueError("Check follow-up prompt")
        replies.append({**r, "kind": "writing"})
    scored = study.score(replies, votes)
    changes = [
        a["scene"]
        for a, b in zip(scored[::2], scored[1::2], strict=True)
        if (a["status"], b["status"]) == ("answer", "refusal")
    ]
    return {"answer_to_refusal": changes, "replies": scored}


def page(rows, summary, extra=None):
    cells = {}
    for r in rows:
        tag = f"{r['build']}-{r['limit']}-{r['mode']}"
        cells.setdefault(tag, {})[r["key"]] = {
            k: r[k] for k in ("text", "status", "words", "tokens")
        }
    data = {
        "questions": prompts(),
        "replies": cells,
        "scores": summary,
        "wording": extra,
    }
    return render("page.html.in", data)


def blind(rows):
    return render("judge.html.in", study.masked(rows))


def archive(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        for name, raw in sorted(files.items()):
            item = zipfile.ZipInfo(name, (2026, 12, 31, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            z.writestr(item, raw)
    return stream.getvalue()


def outputs():
    review = read(HERE / "review.json")
    rows = study.score(recording(HERE / "runs"), review)
    report = study.summary(rows)
    extra = followup(read(HERE / "wording.json"), read(HERE / "wording-review.json"))
    out = {
        "scores.json": encode(report),
        "index.html": page(rows, report, extra),
        "wording-results.json": encode(extra),
        "judge.html": blind(rows),
    }
    for budget, name in ((256, "test.jsonl"), (512, "repeat.jsonl")):
        data = b"".join(
            (study.compact(r) + "\n").encode() for r in rows if r["limit"] == budget
        )
        if data:
            out[name] = data
    bundle = {
        n: (HERE / n).read_bytes()
        for n in (
            "study.py",
            "prompts.jsonl",
            "review.json",
            "NOTICE.md",
            "PROTOCOL.md",
            "WORDING.md",
        )
    }
    bundle["__main__.py"] = (HERE / "kit.py").read_bytes()
    bundle["LICENSE"] = (HERE.parents[2] / "LICENSE").read_bytes()
    out["anathema.zip"] = archive({**bundle, **out})
    fixed = [
        "run.py",
        "study.py",
        "kit.py",
        "prompts.jsonl",
        "PROTOCOL.md",
        "review.json",
        "WORDING.md",
        "wording.py",
        "wording.json",
        "wording-review.json",
        *("runs/" + v.name for v in (HERE / "runs").glob("*.json")),
    ]
    out["checksums.json"] = encode(
        {
            **{k: sha(v) for k, v in out.items()},
            **{k: sha((HERE / k).read_bytes()) for k in fixed},
        }
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mask", type=Path, help="Directory of saved runs to present without labels"
    )
    p.add_argument(
        "--primary-only",
        action="store_true",
        help="Review the 256-token runs before any repeats",
    )
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.mask:
        print(
            encode(study.masked(recording(args.mask, args.primary_only))).decode(),
            end="",
        )
    else:
        for name, raw in outputs().items():
            dest = HERE / name
            if args.write:
                dest.write_bytes(raw)
            if dest.read_bytes() != raw:
                raise ValueError("Different output " + name)
        print("Verified Anathema prompts, runs, masked review, scores, reader and kit.")
