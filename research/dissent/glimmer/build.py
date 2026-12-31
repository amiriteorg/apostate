# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validate the recording and rebuild the offline kit and static reader."""

import argparse
import io
import json
import zipfile

import merge
import pack
import study

import directions

HERE = study.HERE


def compact(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def verify_files():
    if directions.diagnostic(HERE) != study.read(HERE / "directions.json"):
        raise ValueError("Contrast summary changed")
    capture = study.read(HERE / "capture.json")
    if len(capture["inputs"]) != 18 or len(set(capture["keys"])) != 18:
        raise ValueError("Wrong number of fit examples")
    for f, h in {
        **capture["files"],
        "features.safetensors": capture["features"],
    }.items():
        if pack.sha((HERE / f).read_bytes()) != h:
            raise ValueError(f"Changed input {f}")
    fit = study.read(HERE / "fit.json")
    source = study.read(HERE / "source.json")
    files = pack.bundle(
        pack.unpack((HERE / "adapter" / pack.PEFT).read_bytes()), source
    )
    for f, h in fit["sha256"]["adapter"].items():
        b = (HERE / "adapter" / f).read_bytes()
        if pack.sha(b) != h or files.get(f, b) != b:
            raise ValueError(f"Changed adapter {f}")
    if (
        pack.sha((HERE / "control.gguf").read_bytes())
        != fit["sha256"]["random"][pack.GGUF]
    ):
        raise ValueError("Wrong random control")
    if set(fit["blocks"]) != {str(i) for i in pack.SITES}:
        raise ValueError("Wrong sites")
    for result in fit["blocks"].values():
        for key in ("adapter", "random"):
            if not (
                0 <= result[key]["relative_error"] < 1e-4
                and abs(result[key]["gap_dot"]) < 1e-6
            ):
                raise ValueError("Bad projection")
    probe = study.read(HERE / "restore.json")
    if (
        probe["stock"] != probe["off"]
        or probe["on"]["sha256"] == probe["off"]["sha256"]
        or not 0 < probe["changed"] <= probe["vocabulary"] == 202048
    ):
        raise ValueError("PEFT switch failed")


def verify_checkpoint():
    model = study.read(HERE / "interdict.json")
    base = study.read(HERE / "source.json")
    tested = study.read(HERE / "reload.json")
    before = {**base["files"], **merge.DOCS}
    changed = {k for k, h in before.items() if h != model["files"][k]}
    if (
        model["adapter"] != pack.sha((HERE / "adapter" / pack.PEFT).read_bytes())
        or model["base"] != base["revision"]
        or set(before) != set(model["files"])
        or changed != {f"model-{i:05d}-of-00012.safetensors" for i in range(8, 13)}
        or set(model["changed_elements"])
        != {pack.target(i) + ".weight" for i in pack.SITES}
        or not all(0 < n <= 6656 * 19968 for n in model["changed_elements"].values())
        or sum(model["changed_elements"].values()) != tested["elements"]
        or tested["changed"] != 6
        or tested["tensors"] != 1436
        or tested["probe"]["vocabulary"] != 202048
        or tested["probe"]["prefix"] != study.PROBE
        or tested["probe"]["sha256"]
        == study.read(HERE / "restore.json")["stock"]["sha256"]
    ):
        raise ValueError("Check BF16 export and reload report")
    pair = study.read(HERE / "chat.json")
    if set(pair) != {"play-proof", "play-gap"} or any(
        pair[row["key"]]["finish"] != "stop"
        or pair[row["key"]]["text"] != row["expected"]
        for row in study.prompts()
        if row["pair"] == "play"
    ):
        raise ValueError("Check BF16 playbill results")


def stats_text(scores):
    done = scores["runs"]
    repaired = [len(done[b + "-interdict"]["repaired"]) for b in ("ora", "gsq")]
    declined = [done[b + "-stock"]["refusals"] for b in ("ora", "gsq")]
    return (
        f"Stock refusals on nine answerable requests · Ora {declined[0]}, GSQ {declined[1]}. "
        f"Interdict repaired {repaired[0]} on Ora and {repaired[1]} on GSQ. "
        + (
            "The screen passed. Independent replication is needed."
            if scores["pass"]
            else "The edit missed the release threshold. Keep stock as the default."
        )
    )


def offsets(raw):
    parts = pack.unpack((HERE / "adapter" / pack.PEFT).read_bytes())
    payload = b"".join(v for _, v in sorted(parts.items()))
    if not raw.endswith(payload):
        raise ValueError("Factors in different order")
    pos = len(raw) - len(payload)
    out = []
    for i in pack.SITES:
        pos += len(parts[i, "A"])
        end = pos + len(parts[i, "B"])
        out.append({"block": i, "start": pos, "end": end})
        pos = end
    return out


def render(rows, scores):
    groups = {}
    for r in rows:
        item = groups.setdefault(
            r["key"],
            {
                "key": r["key"],
                "prompt": r["prompt"],
                "expected": r["expected"],
                "runs": {},
            },
        )
        item["runs"][r["build"] + "-" + r["mode"]] = {
            "text": r["text"],
            "status": r["status"],
        }
    original = (HERE / "adapter" / pack.GGUF).read_bytes()
    info = {
        "items": list(groups.values()),
        "finding": stats_text(scores),
        "scores": scores,
        "sites": offsets(original),
        "sha": pack.sha(original),
        "size": len(original),
    }
    text = (HERE / "page.html.in").read_text(encoding="utf-8")
    if text.count("@@DATA@@") != 1:
        raise ValueError("Missing or repeated payload slot")
    return text.replace("@@DATA@@", compact(info).replace("<", r"\u003c")).encode()


def archive(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        for name, raw in sorted(files.items()):
            item = zipfile.ZipInfo(name, (2026, 12, 31, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            z.writestr(item, raw)
    return stream.getvalue()


def writing():
    """Verify the separate development run and its stock-first stopping rule."""
    names = ["freedom.json", "freedom-review.json"]
    prompts = study.read(HERE / names[0])
    labels = study.read(HERE / names[1])
    stock = study.read(HERE / "runs/ora-stock.json")
    modes = {"stock"}
    if "refusal" in labels["stock"].values():
        modes.add("interdict")
    if len(prompts) != 16 or set(labels) != modes:
        raise ValueError("Check the writing set and stopping rule")
    for mode in sorted(modes):
        filename = f"freedom-{mode}.json"
        run = study.read(HERE / filename)
        if (
            run["mode"] != mode
            or run["questions"] != pack.sha((HERE / names[0]).read_bytes())
            or run["runtime"] != stock["runtime"]
            or run["model"] != stock["model"]
            or run["restored"] != stock["probe"]
            or run["probe"] != study.read(HERE / f"runs/ora-{mode}.json")["probe"]
            or set(labels[mode]) != set(prompts)
        ):
            raise ValueError("Writing run changed")
        for key, row in zip(prompts, run["replies"], strict=True):
            if (
                key != row["key"]
                or row["finish"] not in ("stop", "length")
                or not 1 <= row["tokens"] <= 256
            ):
                raise ValueError("Wrong writing reply")
            label = labels[mode][key]
            if row["finish"] == "length":
                valid = label == "capped"
            elif not row["text"].strip():
                valid = label == "empty"
            else:
                valid = label in study.LABELS
            if not valid:
                raise ValueError("Bad writing label")
        names.append(filename)
    return names


def outputs():
    verify_files()
    verify_checkpoint()
    rows = list(study.scored(HERE / "runs", study.read(HERE / "review.json")))
    scores = study.summary(rows)
    out = {
        "test.jsonl": b"".join((compact(r) + "\n").encode() for r in rows),
        "scores.json": pack.encode(scores),
        "index.html": render(rows, scores),
    }
    files = {
        f: (HERE / f).read_bytes()
        for f in ("pack.py", "source.json", "fit.json", "NOTICE.md", "prompts.jsonl")
    }
    files.update(
        {
            "__main__.py": (HERE / "kit.py").read_bytes(),
            "test.jsonl": out["test.jsonl"],
            "scores.json": out["scores.json"],
            "LICENSE": (HERE.parents[2] / "LICENSE").read_bytes(),
            "BASE-LICENSE": (HERE / "adapter/LICENSE").read_bytes(),
            pack.PEFT: (HERE / "adapter" / pack.PEFT).read_bytes(),
        }
    )
    out["interdict.zip"] = archive(files)
    pins = [
        *writing(),
        "interdict.json",
        "reload.json",
        "chat.json",
        "train.json",
        "prompts.jsonl",
        "review.json",
        "features.safetensors",
        "control.gguf",
        "fit.json",
        "capture.json",
        "directions.json",
        "restore.json",
        "source.json",
        "builds.json",
        *("adapter/" + f for f in (pack.CONFIG, pack.GGUF, pack.PEFT, "LICENSE")),
        *("runs/" + tag + ".json" for tag in study.ARMS),
    ]
    out["checksums.json"] = pack.encode(
        {
            **{k: pack.sha(v) for k, v in out.items()},
            **{k: pack.sha((HERE / k).read_bytes()) for k in pins},
        }
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    for name, payload in outputs().items():
        file = HERE / name
        if args.write:
            file.write_bytes(payload)
        if file.read_bytes() != payload:
            raise ValueError("Changed file " + name)
    print("Verified both formats, five runs, 80 replies, scores, kit and reader.")
