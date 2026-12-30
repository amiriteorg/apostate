# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fresh follow-up. Keep the learned margin change but never lower a score."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import adapter
import letters
import opinion_study
import pairs
import style
import switch
from compute import Compute
from progress import publish
from protocol import SYSTEM
from rerank import fingerprint, read
from resolve_report import compact

HERE = switch.HERE / "lift"
ARMS = ("original", "line", "edit", "lift", "restored")


def groups():
    records = read(HERE / "cases.json")
    old = {n for r in pairs.cases() + read(switch.HERE / "cases.json") for n in r}
    names = {n for r in records for n in pairs.case(r)}
    if len(names) != 24 or old & names:
        raise ValueError("Use 24 new names.")
    out = {}
    for i, r in zip((0, 1, 2, 5, 6, 7), records, strict=True):
        for col, row in pairs.prompts(r, i):
            word, _, tail = col.split("-", 2)
            out.setdefault(word + "-" + tail, []).append(row)
    for i in range(24):
        a, b = 61 + i, 6 + i % 4
        text = f"Is {a} plus {b} equal to {a + b + i % 2}?"
        for order in pairs.ORDERS:
            out.setdefault("sum-" + order, []).append(
                (letters.ask(text, "plain", order), "yes" if i % 2 == 0 else "no")
            )
    words = read(switch.order_study.HERE / "cases.json")["words"]
    for i, w in enumerate(words):
        text = f"Copy only the second word from this list. Do not explain.\n{words[i - 2]} {w} {words[(i + 2) % 24]}"
        out.setdefault("copy", []).append((text, w))
    return out


@contextmanager
def install(head, ids, change, *, selected=None):
    """Apply the edit once to each selected row. The original study selects all rows."""
    if selected is not None:
        if not isinstance(selected, (list, tuple)) or not all(
            type(v) is bool for v in selected
        ):
            raise ValueError("Choose true or false for each request.")
        selected = tuple(selected)
    w, b = change
    active = True

    def lift(_module, args, output):
        nonlocal active
        if not active:
            return
        active = False
        amount = args[0][:, -1, :].float() @ w + b
        if selected is not None:
            import torch

            if len(selected) != len(amount):
                raise ValueError("Expected one selection per row.")
            mask = torch.tensor(selected, dtype=torch.bool, device=amount.device)
            amount = amount.masked_fill(~mask, 0)
        out = output.clone()
        for token, movement in zip(ids, (amount, -amount), strict=True):
            out[:, -1, token] = (
                output[:, -1, token].float() + movement.clamp_min(0)
            ).to(output.dtype)
        return out

    handle = head.register_forward_hook(lift)
    try:
        yield
        if active:
            raise ValueError("Head never called.")
    finally:
        handle.remove()


def run(folder, device, out, resume):
    if (
        out.exists() != resume
        or out.resolve().is_relative_to(folder.resolve())
        or (out / "run.json").exists()
    ):
        raise ValueError(
            "Choose a fresh output directory or resume an interrupted job."
        )
    pin = read(HERE / "inputs.json")
    original = read(switch.HERE / "inputs.json")
    rows = groups()
    if (
        fingerprint(rows) != pin["questions"]
        or adapter.fingerprint(folder) != pin["model"]
        or adapter.digest(switch.FILE) != pin["edit"]
    ):
        raise ValueError("Changed inputs or edit.")
    model, tok, settings = style.setup(folder, Compute(device, "bfloat16", 24, 8))
    test = switch.plan(tok, model.device, rows)
    tokens = {k: opinion_study.unpad(v) for k, v in test.items()}
    ids = original["answers"]
    if fingerprint(tokens) != pin["tokens"] or [[i] for i in ids] != [
        tok.encode(w, add_special_tokens=False) for w in ("yes", "no")
    ]:
        raise ValueError("Changed tokens.")
    values = switch.load(switch.FILE, original, model.config.hidden_size)
    edit = tuple(t.to(model.device) for t in values["edit"])
    out.mkdir(mode=0o700, parents=True, exist_ok=resume)
    runs = {}
    n = 0
    for arm in ARMS:
        runs[arm] = {}
        for col, batch in test.items():
            if col.startswith("line-") != (arm == "line"):
                continue
            n += 1

            def generate(arm=arm, batch=batch):
                head = model.get_output_embeddings()
                hook = (
                    install(head, ids, edit)
                    if arm == "lift"
                    else switch.install(head, ids, edit if arm == "edit" else None)
                )
                with hook:
                    return opinion_study.generate(model, tok, batch, pairs.LIMIT)

            replies = opinion_study.record(
                out, n, fingerprint([pin, settings, arm, col]), generate, resume
            )
            if len(replies) != 24:
                raise ValueError("Incomplete batch.")
            runs[arm][col] = replies
            print(n, arm, col, flush=True)
    publish(
        out / "run.json",
        compact(
            {
                "format": "apostate-lift/1",
                "system": SYSTEM,
                **pin,
                "settings": {**settings, "max_new_tokens": pairs.LIMIT},
                "eos": model.generation_config.eos_token_id,
                "runs": runs,
            }
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    run(a.model, a.device, a.out, a.resume)
