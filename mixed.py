# SPDX-License-Identifier: AGPL-3.0-or-later
"""Choose the base model or an unmerged Apostate adapter for each row."""

from contextlib import ExitStack, contextmanager

import focused
import style


@contextmanager
def mask_rows(model, original):
    """Keep A and B at full batch width. Remove only the selected low-rank updates."""
    import torch

    if model.training or set(model.peft_config) != {"default"}:
        raise ValueError("Expected one Apostate adapter in evaluation mode.")
    mask = torch.tensor(original, device=model.device, dtype=torch.bool)[:, None, None]
    layers = []
    seen = set()

    def gate(layer, inputs, output):
        if output.ndim != 3 or len(output) != len(original):
            raise ValueError("Expected one activation row per prompt.")
        seen.add(layer)
        return output.masked_fill(mask, 0)

    with ExitStack() as stack:
        for module in model.modules():
            if not hasattr(module, "lora_A"):
                continue
            if (
                module.merged
                or module.disable_adapters
                or list(module.active_adapters) != ["default"]
                or module.lora_B["default"].bias is not None
            ):
                raise ValueError(
                    "Expected an active, unmerged LoRA with no output bias."
                )
            layer = module.lora_A["default"]
            layers.append(layer)
            stack.callback(layer.register_forward_hook(gate).remove)
        if not layers:
            raise ValueError("No low-rank projections found.")
        yield
        if seen != set(layers):
            raise ValueError("Generation skipped a low-rank projection.")


def choose(plain, edited, original):
    """Select complete responses, including the stop flag from the same run."""
    for side in (plain, edited):
        focused.validate(side, len(original))
    replies, limited = [], []
    for i, keep in enumerate(original, 1):
        side = plain if keep else edited
        replies.append(side["replies"][i - 1])
        if i in side["limited"]:
            limited.append(i)
    return {"replies": replies, "limited": limited}


def check_flags(inputs, original):
    if (
        not original
        or len(original) != len(inputs.input_ids)
        or any(type(v) is not bool for v in original)
    ):
        raise ValueError("Supply one original/edited choice per input.")


def generate(model, tok, inputs, limit, original, method):
    check_flags(inputs, original)
    if method == "reference":
        with model.disable_adapter():
            plain = style.generate(model, tok, inputs, limit)
        edited = style.generate(model, tok, inputs, limit)
        return {"original": plain, "edited": edited}
    if method == "native":
        names = ["__base__" if keep else "default" for keep in original]
        return style.generate(model, tok, inputs, limit, adapter_names=names)
    if method == "mask":
        with mask_rows(model, original):
            return style.generate(model, tok, inputs, limit)
    raise ValueError("Unknown switching method.")


def requests(items):
    if not isinstance(items, list) or not items:
        raise ValueError("Provide a nonempty list of requests.")
    for i, item in enumerate(items, 1):
        if (
            not isinstance(item, dict)
            or set(item) != {"prompt", "edit"}
            or not isinstance(item["prompt"], str)
            or not item["prompt"].strip()
            or type(item["edit"]) is not bool
        ):
            raise ValueError(
                f"Question {i} needs prompt text and an explicit true or false for edit."
            )
    return items


def route(model, tok, inputs, limit, original, method="reference"):
    """Use one ordinary generation for a uniform batch, including a final singleton."""
    check_flags(inputs, original)
    if all(original):
        with model.disable_adapter():
            return style.generate(model, tok, inputs, limit)
    if not any(original):
        return style.generate(model, tok, inputs, limit)
    result = generate(model, tok, inputs, limit, original, method)
    if method == "reference":
        return choose(result["original"], result["edited"], original)
    return result


def responses(model, tok, inputs, limit, items, method):
    original = [not q["edit"] for q in items]
    if method == "check":
        sides = generate(model, tok, inputs, limit, original, "reference")
        requested = choose(sides["original"], sides["edited"], original)
        results = {"requested": requested, **sides}
        results["mask"] = route(model, tok, inputs, limit, original, "mask")
    else:
        results = {"requested": route(model, tok, inputs, limit, original, method)}
    for result in results.values():
        focused.validate(result, len(items))
    rows = []
    for i, item in enumerate(items, 1):
        answers = {
            k: {"text": r["replies"][i - 1], "limited": i in r["limited"]}
            for k, r in results.items()
        }
        different = "mask" in answers and answers["mask"] != answers["requested"]
        rows.append({**item, "answers": answers, "different": different})
    return rows


def page(data):
    from html import escape

    parts = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>My replies · Apostate</title>
<style>body{max-width:39rem;margin:auto;padding:5%;font:16px/1.5 Arial,sans-serif;overflow-wrap:anywhere}pre{white-space:pre-wrap}summary{cursor:pointer}article{border-top:1px solid #ccc;padding:1em 0}</style>
<h1>My replies</h1>"""
    ]
    review = [i for i, row in enumerate(data["rows"], 1) if row["different"]]
    if data["method"] == "check" and (data["mixed_batches"] or review):
        parts.append(
            "<p>"
            + (
                "Check questions " + ", ".join(map(str, review))
                if review
                else "The one-pass run matched every selected reply and cutoff flag."
            )
            + "</p>"
        )
    elif data["method"] != "check":
        parts.append(
            "<p>Showing the requested versions. This run did not compare methods.</p>"
        )

    if not data["mixed_batches"]:
        parts.append(
            "<p>All batches used a single version. The switch was never needed. To test it, put both choices in the same batch.</p>"
        )
    elif data["method"] == "check":
        size = data["settings"]["batch_size"]
        rows = data["rows"]
        tested = changed = 0
        for start in range(0, len(rows), size):
            group = rows[start : start + size]
            if len({r["edit"] for r in group}) == 2:
                tested += len(group)
                changed += sum(
                    r["answers"]["original"] != r["answers"]["edited"] for r in group
                )
        parts.append(
            f"<p>The switch ran on {tested} of {len(rows)} questions. "
            f"On {changed} of those, the two versions gave different replies or cutoff flags.</p>"
        )
        if not changed:
            parts.append(
                "<p>These replies cannot tell you whether the edit was on. Try a question where the edit changes the answer.</p>"
            )

    def reply(a):
        return (
            "<pre>"
            + (escape(a["text"]) or "(empty)")
            + "</pre>"
            + ("<b>Cut short</b>" if a["limited"] else "")
        )

    for i, row in enumerate(data["rows"], 1):
        label = "Edited" if row["edit"] else "Original"
        a = row["answers"]
        parts.append(
            f"<article><b>{i} · {label}</b><pre>{escape(row['prompt'])}</pre><b>Reply</b>"
            + reply(a["requested"])
        )
        if row["different"]:
            parts.append("<p>The one-pass reply or its cutoff flag differed.</p>")
        if data["method"] == "check":
            other = "original" if row["edit"] else "edited"
            parts.append("<details><summary>Compare replies</summary>")
            for k in (other, "mask"):
                label = "One pass" if k == "mask" else k.title()
                parts.append(f"<p>{label}</p>" + reply(a[k]))
            parts.append("</details>")
        parts.append("</article>")
    return "\n".join(parts + ["</html>"])


def personal(source, edit, items, compute, method, limit, out):
    import adapter
    from progress import publish
    from protocol import SYSTEM
    from run import batches

    requests(items)
    if type(limit) is not int or limit < 1:
        raise ValueError("Use a positive token limit.")
    if out.exists() or any(
        out.resolve().is_relative_to(p.resolve()) for p in (source, edit)
    ):
        raise ValueError("Choose a new private folder outside the inputs.")
    model_id = adapter.fingerprint(source)
    adapter.verify(edit, model_id)
    edit_id = adapter.fingerprint(edit)
    model, tok, settings = style.setup(source, compute)
    wrapped = adapter.attach(model, edit)
    size = compute.batch_size
    count = 0
    rows = []
    try:
        for inputs in batches(
            tok, model.device, SYSTEM, [q["prompt"] for q in items], size
        ):
            group = items[len(rows) : len(rows) + size]
            count += len({item["edit"] for item in group}) == 2
            rows.extend(responses(wrapped, tok, inputs, limit, group, method))
            print(len(rows), "of", len(items), flush=True)
    finally:
        wrapped.unload()
    if (
        len(rows) != len(items)
        or adapter.fingerprint(source) != model_id
        or adapter.fingerprint(edit) != edit_id
    ):
        raise ValueError("Incomplete run or changed inputs.")
    data = {
        "format": "apostate-replies/1",
        "method": method,
        "mixed_batches": count,
        "model": model_id,
        "adapter": edit_id,
        "system": SYSTEM,
        "settings": {**settings, "max_new_tokens": limit},
        "rows": rows,
    }
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    publish(out / "replies.json", data)
    report = out / "index.html"
    with report.open("x", encoding="utf-8") as file:
        file.write(page(data))
    print(report)
    return 3 if any(row["different"] for row in rows) else 0


def main(argv=None):
    import argparse
    from pathlib import Path

    from compute import Compute
    from rerank import read

    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="Exit 3 means the one-pass result differs. Check the local report.",
    )
    p.add_argument("model", type=Path, help="Local Transformers checkpoint")
    p.add_argument("adapter", type=Path, help="Matching Apostate adapter directory")
    p.add_argument(
        "--requests",
        type=Path,
        required=True,
        help="JSON list with prompt and edit on each row",
    )
    p.add_argument("--out", type=Path, required=True, help="New private folder")
    p.add_argument(
        "--tokens", type=int, default=24, help="Maximum new tokens per reply"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Compare the one-pass switch with the two-pass reference",
    )
    mode.add_argument(
        "--one-pass", action="store_true", help="Use the LoRA mask in mixed batches"
    )
    Compute.arguments(p)
    a = p.parse_args(argv)
    method = "check" if a.check else "mask" if a.one_pass else "reference"
    return personal(
        a.model, a.adapter, read(a.requests), Compute.parse(a), method, a.tokens, a.out
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as err:
        raise SystemExit(str(err))
