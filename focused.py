# SPDX-License-Identifier: AGPL-3.0-or-later
"""Retest selected questions without changing batch neighbours or input widths."""

import style
from run import batches

FORMAT = "apostate-focus/1"
MODES = ("alone", "padded", "batch")


def select(plan, focus):
    valid = {i for group in plan for i in group}
    if (
        not focus
        or any(type(i) is not int or i not in valid for i in focus)
        or len(focus) != len(set(focus))
    ):
        raise ValueError(
            "Choose distinct question numbers from this pack, starting at one."
        )
    return [group for group in plan if set(group).intersection(focus)]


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
