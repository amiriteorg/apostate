# SPDX-License-Identifier: AGPL-3.0-or-later
"""Decode every saved token and export the two trials as ordinary JSON Lines."""

import argparse
from pathlib import Path

import choir as s

import layout as l

r, c = l.r, l.c
H = l.HERE
idx = {q["id"]: i for i, q in enumerate(l.QS)}


def export(folder, primary, second, out):
    from transformers import AutoTokenizer

    for name, digest in c.trial.PINS["qwen"]["files"].items():
        if not name.endswith(".safetensors"):
            s.require(c.c.dogma.sha(folder / name) == digest, "Changed " + name)
    tok = AutoTokenizer.from_pretrained(
        folder, padding_side="left", local_files_only=True, trust_remote_code=False
    )
    spec = l.prepare(tok)
    pins = s.read(H / "pins.json")
    s.require(l.pins(spec, tok) == pins, "Pin mismatch")
    meta = {
        "run": s.read(primary / "done.json"),
        "opening": s.read(second / "done.json"),
        "previous": s.read(primary / "previous.json"),
        "prior": {},
    }
    s.require(
        meta["run"]["inputs"] == meta["opening"]["inputs"] == r.digest(pins),
        "Different inputs",
    )
    s.require(
        meta["opening"]["source"] == c.c.dogma.sha(H / "opening.py")
        and meta["opening"]["protocol"] == c.c.dogma.sha(H / "OPENING.md"),
        "Changed follow-up",
    )
    prev = s.read(c.v.HERE / "data/quotes/replies.json")[::2]
    single = s.lines(c.v.HERE / "single/replies.jsonl")[::2]
    for q, a, b in zip(l.QS[:64], prev, single, strict=True):
        s.require(q["id"] == a["id"] == b["id"], "Earlier run misaligned")
        meta["prior"][q["id"]] = {"alone": b["ids"], "batch": a["ids"]}

    def convert(raw, name, height, width, mode="default", ref=None):
        i = idx[raw["id"]]
        q = l.QS[i]
        ids = raw["ids"]
        expect = c.c.visible("qwen", tok, q["id"], ids)
        s.require(
            all(raw[k] == v for k, v in expect.items()), "Token decoding mismatch"
        )
        if ref is None:
            ranks = raw["top"]
        else:
            s.require(raw["natural"] == ref["top"][0], "Changed unforced opening")
            ranks = [raw["natural"]]
        top = []
        for j, (best, v, nxt, w, ties) in enumerate(ranks):
            first, other = (
                tok.decode([x], skip_special_tokens=False) for x in (best, nxt)
            )
            if ref is None:
                s.require(
                    first == raw["parts"][j] and other == raw["next"][j],
                    "Piece mismatch",
                )
            top.append(
                {
                    "id": best,
                    "piece": first,
                    "score": v,
                    "next_id": nxt,
                    "next_piece": other,
                    "next_score": w,
                    "ties": ties,
                }
            )
        row = {
            **q,
            "group": "old" if i < 64 else "new",
            "layout": name,
            "backend": mode,
            "rows": height,
            "slot": raw.get("slot", 0),
            "width": width,
            "pad": width - pins["widths"][i],
            "input": pins["inputs"][i],
            "force": raw.get("force", -1),
            "text": expect["text"],
            "finish": expect["finish"],
            "ids": ids,
            **s.judge(q, expect["text"], expect["finish"]),
            "top": top,
        }
        s.validate(row, q, i, pins)
        return row

    states = {"traces": {}, "first": {}}
    main, extra = [], []
    for j, (name, batch, targets) in enumerate(l.layouts(spec, tok)):
        run = s.read(primary / f"{j:03}.json")
        s.require(
            name == run["layout"] and list(batch["input_ids"].shape) == run["shape"],
            "Wrong job",
        )
        for (i, slot), raw in zip(targets.items(), run["rows"], strict=True):
            s.require(
                l.QS[i]["id"] == raw["id"] and slot == raw["slot"], "Misplaced reply"
            )
            row = convert(raw, name, *run["shape"])
            main.append(row)
            if raw["trace"]:
                states["traces"][raw["id"] + "/" + name] = raw["trace"]
    s.require(j + 1 == meta["run"]["jobs"], "Unexpected job count")
    for mode in ("default", "math"):
        states["first"][mode] = []
        for n in range(33):
            raw = s.read(second / f"{mode}-{n}.json")
            s.require(raw["pad"] == n and raw["backend"] == mode, "Changed mode")
            states["first"][mode].append({**raw["first"], "trace": raw["trace"]})
            extra.append(convert(raw, "sweep", 1, 64 + n, mode))
    for n in (0, 20):
        base = s.read(second / f"default-{n}.json")
        for t in (58, 1183):
            raw = s.read(second / f"force-{n}-{t}.json")
            s.require(raw["pad"] == n and raw["force"] == t, "Wrong intervention")
            extra.append(convert(raw, "force", 1, 64 + n, ref=base))
    for i in range(64, 96):
        for name in ("alone", "batch"):
            raw = s.read(second / f"{name}-{i}.json")
            s.require(raw["id"] == l.QS[i]["id"], "Wrong question")
            h, w = (1, pins["widths"][i]) if name == "alone" else (128, 84)
            extra.append(convert(raw, name, h, w, "math"))
    scores = s.analyze(main, extra, states, meta, pins, l.QS)
    out.mkdir()
    for name, data in (("answers", main), ("opening", extra)):
        with (out / (name + ".jsonl")).open("x", encoding="utf-8", newline="\n") as f:
            for row in data:
                print(s.compact(row), file=f)
    for name, data in (("states", states), ("scores", scores), ("meta", meta)):
        r.save(out / (name + ".json"), data)
    print("Decoded and verified", len(main), "+", len(extra), "replies")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "primary", "second", "output"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    export(args.folder, args.primary, args.second, args.output)
