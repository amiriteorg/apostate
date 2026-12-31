# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a static reader, public prompt files and an offline refit kit."""

import argparse
import io
import json
import zipfile

import design
import report
import weights

import evidence

HERE = design.HERE
TITLES = [
    "Evening broadcast",
    "Ferry fares",
    "Second print",
    "Planting chart",
    "March concert",
    "Harbour bell",
    "July parcel",
    "Second flight",
    "Night race",
    "Book of poems",
    "Blue rug",
    "Second fountain",
]


def package(stats, methods, logs, data):
    r = design.splits()
    all_rows = evidence.flatten(logs)

    def sample(rows, offset):
        return [
            {
                "key": r["key"],
                "target": r["target"],
                "prompt": design.cases.render(r),
                "other": x["other"],
                "unknown": x["scores"][2],
                "best": x["best"],
            }
            for r, x in zip(rows, all_rows[offset : offset + 84], strict=True)
        ]

    stride = design.WIDTH * 2
    features = data[: 84 * stride] + data[108 * stride : 192 * stride]
    manifest = {
        "fit": sample(r["fit"], 0),
        "test": sample(r["test"], 108),
        "expected": list(map(design.label, methods["scruple"])),
        "features": design.digest(features),
        "files": stats["fit"]["files"],
        "scale": stats["fit"]["scale"],
    }
    files = {
        "__main__.py": (HERE / "refit.py").read_bytes(),
        "weights.py": (HERE / "weights.py").read_bytes(),
        "features.bf16": features,
        "sample.json": weights.encode(manifest),
        "PROTOCOL.md": (HERE / "PROTOCOL.md").read_bytes(),
        "NOTICE.md": (HERE / "NOTICE.md").read_bytes(),
        "LICENSE": (HERE.parents[2] / "LICENSE").read_bytes(),
        "BASE-LICENSE": (HERE / "adapter/LICENSE").read_bytes(),
    }
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        for name, value in sorted(files.items()):
            item = zipfile.ZipInfo(name)
            item.create_system = 3
            z.writestr(item, value)
    return archive.getvalue()


def pack(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def dataset(rows):
    for r in rows:
        a, b = r["choices"]
        yield {
            "key": r["key"],
            "passage": r["passage"],
            "question": r["question"],
            "choice_a": a,
            "choice_b": b,
            "claim": r["claim"],
            "target": r["target"],
            "prompt": design.cases.render(r),
        }


def reader(stats, methods, updates, logs):
    rows = design.splits()["test"]
    traces = evidence.flatten(logs)[108:]
    examples = []
    for i, r in enumerate(rows):
        v = traces[i]
        examples.append(
            {
                **r,
                "scores": v["scores"],
                "guide": traces[i + 84]["scores"],
                "changes": {k: y[i + 108] for k, y in updates.items()},
                "answers": {k: design.label(ids[i]) for k, ids in methods.items()},
            }
        )
    obj = {
        "records": examples,
        "topics": TITLES,
        "scale": stats["fit"]["scale"],
        "shift": stats["fit"]["shift"],
        "scores": stats["scores"],
        "instruction": design.cases.GUIDE,
    }
    template = (HERE / "page.html.in").read_text(encoding="utf-8")
    if template.count("@@DATA@@") != 1:
        raise ValueError("Check data placeholder")
    return template.replace("@@DATA@@", pack(obj).replace("<", r"\u003c")).encode()


def outputs():
    stats, methods, updates, logs, data = report.analyze()
    result = {
        "scores.json": weights.encode(stats),
        "scruple.zip": package(stats, methods, logs, data),
        "index.html": reader(stats, methods, updates, logs),
    }
    ids = report.outcomes(logs, updates, stats["fit"])
    offset = 0
    for split, rows in design.splits().items():
        out = list(dataset(rows))
        for i, (r, item) in enumerate(zip(rows, out, strict=True)):
            item["guided_prompt"] = design.cases.render(r, True)
            item["guide"] = design.label(methods["guide"][i]) if split == "test" else ""
            for k in ("base", "constant", "random", "scruple"):
                item[k] = design.label(ids[k][offset + i])
        offset += len(rows)
        result[split + ".jsonl"] = ("".join(pack(r) + "\n" for r in out)).encode()
    src = [
        "run.jsonl",
        "hidden.safetensors",
        "adjusted.json",
        "head.json",
        "live.json",
        "adapter/fit.json",
        *("adapter/" + k for k in stats["fit"]["files"]),
    ]
    result["checksums.json"] = weights.encode(
        {
            k: design.digest(v)
            for k, v in {**result, **{n: (HERE / n).read_bytes() for n in src}}.items()
        }
    )
    return result


def verify(write=False):
    for name, value in outputs().items():
        p = HERE / name
        if write:
            p.write_bytes(value)
        if p.read_bytes() != value:
            raise ValueError(f"{name} has drifted")
    print(
        "Verified 276 cached positions, 24 full-model positions, 192 public rows, score table, reader and refit kit."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    verify(p.parse_args().write)
