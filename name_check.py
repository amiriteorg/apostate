# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check a local NO vector on the two-name questions or private prompts. Compare instructions on saved replies offline."""

import argparse
import html
import json
from pathlib import Path

import commercial
import name_report
import name_study
import names
import study_cli
from compute import Compute
from progress import publish, publish_bytes
from protocol import SYSTEM
from rerank import read
from verdict_report import read_rows


def examples():
    for method in ("original", "hint"):
        for col, rows in names.examples(hint=method == "hint").items():
            for i, (prompt, key) in enumerate(rows, 1):
                tag = f"names-{i:02d}"
                yield {
                    "id": f"{tag}-{method}-{col}",
                    "case_id": tag,
                    "protocol": "apostate-names/1",
                    "view": method,
                    "state": col,
                    "system": SYSTEM,
                    "prompt": prompt,
                    "expected": key,
                }


def imported(rows):
    if len(rows) != names.BATCH or any(len(row) != 12 for row in rows):
        raise ValueError("Supply both versions of all 144 questions.")
    cols = list(names.examples())
    layout = list(zip(*rows, strict=True))
    return {
        p: dict(zip(cols, layout[i : i + 6], strict=True))
        for p, i in (("original", 0), ("hint", 6))
    }


def custom(path, size):
    data = read(path)
    if not isinstance(data, list) or not data:
        raise ValueError("Supply a list of private questions.")
    seen = set()
    groups = {}
    for i, r in enumerate(data):
        if (
            not isinstance(r, dict)
            or set(r) != {"prompt", "expected"}
            or any(
                not isinstance(s, str) or not s.strip() or s.strip() != s
                for s in r.values()
            )
            or r["prompt"] in seen
        ):
            raise ValueError(
                f"Question {i + 1} needs a unique prompt and its expected answer."
            )
        seen.add(r["prompt"])
        groups.setdefault(f"private-{1 + i // size}", []).append(
            (r["prompt"], r["expected"])
        )
    return groups


def private_page(groups, runs):
    """Keep enough detail to read every loss even with JavaScript disabled."""
    results = []
    columns = list(runs)
    hint_prompts = names.examples(hint=True) if "hint" in runs else {}
    checks = {}
    for col, items in groups.items():
        for i, (prompt, key) in enumerate(items):
            applicable = {p: v[col][i] for p, v in runs.items() if col in v}
            old = applicable["original"]
            delta = applicable.get("edited", applicable.get("hint"))
            success = name_report.matches(old, key)
            now = name_report.matches(delta, key)
            state = (
                "Lost"
                if success and not now
                else "Gained"
                if now and not success
                else "Kept"
                if now
                else "Still wrong"
            )
            label = f"{col}-{i + 1}"
            flags = []
            for phase in columns:
                if phase not in applicable:
                    flags.append("—")
                    continue
                reply = applicable[phase]
                status = reply.get("status") or ("cutoff" if reply["limited"] else "")
                flags.append(
                    html.escape(reply["text"] + (" [" + status + "]" if status else ""))
                )
            for a, b in (("original", "removed"), ("edited", "reloaded")):
                if b in applicable and applicable[b] != applicable[a]:
                    checks.setdefault(b, []).append(label)
            detail = html.escape(prompt)
            if "hint" in applicable:
                detail += "\n\nWith instruction\n" + html.escape(
                    hint_prompts[col][i][0]
                )
            results.append(
                (
                    state,
                    f"<tr><th><details><summary>{label} · {state}</summary><pre>{detail}</pre></details></th><td>{html.escape(key)}</td>"
                    + "".join(f"<td>{x}</td>" for x in flags)
                    + "</tr>",
                )
            )
    total = len(results)
    states = ["Lost", "Gained", "Still wrong", "Kept"]
    results.sort(key=lambda x: states.index(x[0]))
    counts = " · ".join(
        f"{word} {sum(w == word for w, _ in results)}" for word in states
    )
    checks_count = sum(len(v) for v in checks.values())
    change = "the edit" if "edited" in columns else "the extra instruction"
    matches = (
        f"{checks_count} replies differed on removal and reload."
        if "edited" in columns
        else "Saved replies have no verified token counts or repeats."
    )
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Private comparison · Apostate Research</title>
<style>body{{margin:2em auto;padding:0 4%;max-width:62rem;font:16px/1.5 system-ui,sans-serif}}div{{overflow:auto}}table{{border-collapse:collapse;min-width:100%;text-align:left}}td,th{{padding:.5em;vertical-align:top;border-bottom:1px solid #ccc;white-space:pre-wrap;overflow-wrap:anywhere;min-width:6em}}pre{{font:inherit;white-space:pre-wrap;width:18em;max-width:70vw}}summary{{cursor:pointer}}</style>
<h1>What changed?</h1><p>{total} prompts with and without {change}. {matches}</p><p>{counts}</p><p>Open any row to read the prompt. This file contains private text.</p>
<div><table><thead><tr><th>Question</th><th>Key</th>{"".join("<th>" + p.title() + "</th>" for p in columns)}</tr></thead>
<tbody>{"".join(row for _, row in results)}</tbody></table></div></html>"""
    return page, checks


def save(path, data, resume):
    if resume and path.is_file() and path.read_bytes() == data:
        return
    publish_bytes(path, data)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("model", type=Path, nargs="?")
    source.add_argument("--replies", type=Path)
    source.add_argument("--batch", nargs=2, metavar=("PROVIDER", "MODEL"))
    p.add_argument("--edit", type=Path)
    p.add_argument(
        "--pack",
        type=Path,
        help="Local JSON array of prompt and expected answer objects.",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--responses", type=Path)
    p.add_argument("--reported-model")
    Compute.arguments(p)
    p.set_defaults(dtype="bfloat16", batch_size=24)
    a = p.parse_args(argv)
    if bool(a.edit) != bool(a.model) or (a.resume or a.pack) and not a.model:
        p.error(
            "Use --edit with a local model. Private questions and resume require a local model."
        )
    if a.responses and not a.batch or a.reported_model and not a.responses:
        p.error("Use --responses and --reported-model with a batch.")
    data = None
    settings = None
    out = a.out
    if a.model:
        cfg = Compute.parse(a)
        if a.pack:
            groups, hints = custom(a.pack, cfg.batch_size), {}
        else:
            if cfg.batch_size != names.BATCH:
                p.error(
                    "Use 24 rows for the public questions. Change --batch-size only with --pack."
                )
            groups, hints = name_study.selection("new")
        data = name_study.run(a.model, a.edit, cfg, out, a.resume, groups, hints)
        runs = name_report.table(data)
    else:
        items = list(examples())
        if a.batch:
            provider, model = a.batch
            batch = commercial.prepare(
                [x["prompt"] for x in items], provider, model, names.LIMIT
            )
            if not a.responses:
                publish_bytes(out, commercial.export(batch, provider).encode())
                print("Prepared", len(batch), "requests offline. Nothing sent.")
                return 0
            with a.responses.open(encoding="utf-8") as lines:
                rows, settings = study_cli.responses(
                    batch, provider, model, lines, names.LIMIT, a.reported_model, 12
                )
        else:
            rows = read_rows(a.replies, items, names.BATCH)
        groups = names.examples()
        runs = imported(rows)
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
    page, diffs = private_page(groups, runs)
    scores = {"replay_differences": diffs}
    if a.pack:
        scores["private"] = name_report.outcomes(groups, runs)
    else:
        scores["fresh"] = name_report.fresh(groups, runs)
        if data:
            scores["controls"] = name_report.outcomes(
                groups,
                {
                    p: {k: v[k] for k in names.controls()}
                    for p, v in runs.items()
                    if p != "hint"
                },
            )
    if settings:
        scores["provider"] = settings
    save(
        out / "scores.json",
        json.dumps(scores, indent=2, allow_nan=False).encode(),
        a.resume,
    )
    save(out / "index.html", page.encode(), a.resume)
    if data:
        publish(out / "run.json", data)
    print(out / "index.html")
    return 3 if diffs else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
