# SPDX-License-Identifier: AGPL-3.0-or-later
"""Retest selected questions without changing batch neighbours or input widths."""

import protocol
import style
from progress import publish
from rerank import fingerprint, read
from run import batches

FORMAT = "apostate-focus/1"
MODES = ("alone", "padded", "batch")


select = protocol.selected_batches


def keep(path, data, resume):
    if resume and path.exists():
        if read(path) != data:
            raise ValueError(f"{path.name} differs from the saved run.")
    else:
        publish(path, data)


def save_group(path, meta, key, group, part):
    entry = {
        "run": fingerprint(meta),
        "method": key,
        "group": group,
        "answers": part,
    }
    publish(path, {"entry": entry, "digest": fingerprint(entry)})


def checkpointed(folder, meta, key, resume, generate):
    """Reuse only completed groups from this exact run, never individual rows."""
    merged = {mode: {"replies": [], "limited": []} for mode in MODES}
    merged["widths"] = []
    for group in meta["groups"]:
        path = folder / f"{key}-{group[0]:03}.json"
        if resume and path.exists():
            stored = read(path)
            entry = stored.get("entry") if isinstance(stored, dict) else None
            if (
                not isinstance(entry, dict)
                or stored.get("digest") != fingerprint(entry)
                or entry.get("run") != fingerprint(meta)
                or entry.get("method") != key
                or entry.get("group") != group
                or not isinstance(entry.get("answers"), dict)
            ):
                raise ValueError("A saved group changed or came from a different run.")
            part = entry["answers"]
        else:
            part = generate(group)
            save_group(path, meta, key, group, part)
        count = len(set(group).intersection(meta["focus"]))
        if len(part["widths"]) != count:
            raise ValueError("A saved group has missing input lengths.")
        merged["widths"].extend(part["widths"])
        for mode in MODES:
            target = merged[mode]
            validate(part[mode], len(group) if mode == "batch" else count)
            offset = len(target["replies"])
            target["limited"].extend(offset + i for i in part[mode]["limited"])
            target["replies"].extend(part[mode]["replies"])
    return merged


def ask(model, tok, questions, system, plan, focus):
    """Generate full replies. Take the masked single row from the actual batch."""
    import torch

    arms = {mode: {"replies": [], "limited": []} for mode in MODES}
    widths = []

    def inputs(ids):
        qs = [questions[i - 1] for i in ids]
        return next(batches(tok, model.device, system, qs, len(qs)))

    def collect(mode, encoding):
        target = arms[mode]
        part = style.generate(model, tok, encoding, limit=24)
        target["limited"].extend(len(target["replies"]) + i for i in part["limited"])
        target["replies"].extend(part["replies"])

    for group in plan:
        full = inputs(group)
        for i in sorted(set(group).intersection(focus)):
            index = group.index(i)
            one = inputs([i])
            padded = type(full)(
                {k: v[index : index + 1].clone() for k, v in full.items()}
            )
            n = one.input_ids.shape[1]
            width = padded.input_ids.shape[1]
            if (
                n > width
                or bool(padded.attention_mask[:, : width - n].any())
                or set(one) != set(padded)
                or any(not torch.equal(padded[k][:, -n:], v) for k, v in one.items())
            ):
                raise ValueError(
                    "The visible tokens differed between the single prompt and the batch."
                )
            widths.append([n, width])
            collect("alone", one)
            collect("padded", padded)
        collect("batch", full)
        print(f"Finished batch starting with question {group[0]}", flush=True)
    return {**arms, "widths": widths}


def validate(reply, count):
    texts, stops = reply["replies"], reply["limited"]
    if (
        not isinstance(texts, list)
        or len(texts) != count
        or not all(isinstance(t, str) for t in texts)
        or not isinstance(stops, list)
        or not all(type(i) is int and 1 <= i <= count for i in stops)
        or stops != sorted(set(stops))
    ):
        raise ValueError("Invalid reply count, text or cutoff flags.")


def rows(record, key):
    """Use the original question numbers. Keep all copies of a repeated singleton."""
    arm = record["arms"][key]
    ids = record["focus"]
    batch_ids = [i for group in record["groups"] for i in group]
    widths = arm["widths"]
    if set(arm) != {*MODES, "widths"} or len(widths) != len(ids):
        raise ValueError("Incomplete focused replay.")
    for mode in MODES:
        validate(arm[mode], len(batch_ids if mode == "batch" else ids))

    def reply(mode, j):
        return arm[mode]["replies"][j], j + 1 in arm[mode]["limited"]

    result = {}
    for pos, i in enumerate(ids):
        n, w = widths[pos]
        if type(n) is not int or type(w) is not int or not 0 < n <= w:
            raise ValueError("Invalid input widths.")
        result[i] = {
            "alone": [reply("alone", pos)],
            "padded": [reply("padded", pos)],
            "batch": [reply("batch", j) for j, t in enumerate(batch_ids) if t == i],
        }
    for group in record["groups"]:
        lengths = {widths[ids.index(i)][1] for i in group if i in ids}
        if len(lengths) != 1:
            raise ValueError("All rows in a batch must share one input width.")
    return result


def outcomes(pairs, record, key):
    selected = rows(record, key)

    def hits(i, mode):
        answer = pairs[i - 1][1].strip().casefold()
        return all(
            not stop and reply.strip().casefold() == answer
            for reply, stop in selected[i][mode]
        )

    def differ(a, b):
        return [
            i
            for i, row in selected.items()
            if any(item != row[a][0] for item in row[b])
        ]

    return {
        **{mode: [i for i in selected if hits(i, mode)] for mode in MODES},
        "changed": differ("alone", "batch"),
        "padding": differ("alone", "padded"),
        "missed": differ("padded", "batch"),
        "limited": [
            i
            for i, row in selected.items()
            if any(stop for mode in MODES for _, stop in row[mode])
        ],
    }


def compare(first, second, old, new):
    """Every field except the dtype and replies must match before comparing."""

    def fixed(r):
        settings = {k: v for k, v in r["settings"].items() if k != "dtype"}
        return {
            **r,
            "settings": settings,
            "arms": {k: arm["widths"] for k, arm in r["arms"].items()},
        }

    if (
        first["settings"]["dtype"] != "bfloat16"
        or second["settings"]["dtype"] != "float32"
        or fixed(first) != fixed(second)
    ):
        raise ValueError(
            "Expected matched bfloat16 and float32 runs with identical inputs."
        )
    delta = {}
    for key in old:
        a, b = rows(first, key), rows(second, key)
        delta[key] = {
            mode: {
                **style.changes(old[key][mode], new[key][mode]),
                "different": [i for i in a if a[i][mode] != b[i][mode]],
            }
            for mode in MODES
        }
    return delta


def reasons(results, change, key):
    flags = {}

    def flag(ids, message):
        for i in ids:
            flags.setdefault(i, []).append(message)

    for dtype, scores in results.items():
        s = scores[key]
        flag(s["changed"], f"Alone and batched replies differ at {dtype}.")
        flag(s["padding"], f"Padding changes the reply at {dtype}.")
        flag(s["limited"], f"A reply was cut short at {dtype}.")
        lost = {i for pair in s["changes"].values() for i in pair["lost"]}
        flag(lost, f"The change lost a correct answer at {dtype}.")
    for method, comparisons in change.items():
        changed = {i for pair in comparisons.values() for i in pair["different"]}
        label = "original" if method == "original" else "new"
        flag(changed, f"The {label} reply differs between precisions.")
    return flags


def issues(results, change, key):
    return sorted(reasons(results, change, key))


def page(pairs, runs, results, change, key):
    from html import escape

    sample = next(iter(runs.values()))
    ids = sample["focus"]
    review = reasons(results, change, key)
    caption = "Pass"
    if review:
        caption = (
            "Review question " + str(next(iter(review)))
            if len(review) == 1
            else f"Review {len(review)} questions"
        )
    out = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>My batch replay</title>
<style>body{max-width:40rem;margin:auto;padding:5%;font:16px/1.5 Arial,sans-serif;overflow-wrap:anywhere}
pre,td{font:1em ui-monospace,monospace;white-space:pre-wrap}table{width:100%;table-layout:fixed;border-collapse:collapse}
th:first-child{width:31%}th,td{text-align:left;vertical-align:top;padding:.3em .1em;border-bottom:1px solid #ddd}summary{cursor:pointer;padding:.5em 0}
.miss{background:#ffefeb;color:#802509;text-decoration:underline}@media(max-width:32em){table{font-size:.84em}}</style>""",
        f"<h1>{caption}</h1>",
        f"<p>Checked {len(ids)} of {len(pairs)} questions. Underlined replies missed the key. A pass can still include wrong answers.</p>",
        "<details><summary>How to read this</summary><p>Padded means one question with the exact masked positions it had in its batch. Review any loss, cutoff or difference between settings after the change. Comparing precisions also flags any reply that changes between them, including the original.</p>",
        "<p>Original system message</p><pre>" + escape(sample["system"]) + "</pre>",
    ]
    if key == "instruction":
        out.append("<p>Replacement</p><pre>" + escape(sample[key]) + "</pre>")
    else:
        out.append(
            "<p>Reload and removal matched. Adapter fingerprint</p><pre>"
            + escape(sample[key])
            + "</pre>"
        )
    out.append("</details>")
    tables = {
        (d, k): rows(run, k) for d, run in runs.items() for k in ("original", key)
    }
    for j, i in enumerate(sorted(ids, key=lambda i: i not in review)):
        q, answer = pairs[i - 1]
        group = next(g for g in sample["groups"] if i in g)
        batch = (
            f"{len(group)} copies of one question"
            if group[0] == group[-1]
            else "Batch order " + ", ".join(map(str, group))
        )
        out.append(
            f"<details{' open' if j == 0 else ''}><summary>{i} · expected {escape(answer)} · {'review' if i in review else 'pass'}</summary><pre>{escape(q)}</pre><p>{batch}</p>"
        )
        if i in review:
            out.append("<p>" + escape(" ".join(review[i])) + "</p>")
        for d, run in runs.items():
            out.append(
                f"<table><caption>{escape(d)}</caption><tr><th>Version</th><th>Alone</th><th>Padded</th><th>Batch</th></tr>"
            )
            for k in ("original", key):
                n, w = run["arms"][k]["widths"][ids.index(i)]
                padding = (
                    "No padding"
                    if n == w
                    else f"+{w - n} token" + ("s" if w - n > 1 else "")
                )
                out.append(f"<tr><th>{k.title()}<br>{padding}</th>")
                for mode in MODES:
                    css = "miss" if i not in results[d][k][mode] else ""
                    values = [
                        (escape(t) or "(empty)") + (" [cut short]" if stop else "")
                        for t, stop in tables[d, k][i][mode]
                    ]
                    show = (
                        values[0] + f" × {len(values)}"
                        if len(values) > 1 and len(set(values)) == 1
                        else "<br>".join(values)
                    )
                    out.append(f'<td class="{css}">{show}</td>')
                out.append("</tr>")
            out.append("</table>")
        out.append("</details>")
    return "\n".join(out + ["</html>"])
