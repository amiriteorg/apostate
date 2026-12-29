# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the single-user study and isolate the first token of the earlier failure."""

import argparse
from pathlib import Path

import alone
import preserve
from compute import Compute
from rerank import fingerprint, read
from run import batches

HERE = alone.HERE
PACK = HERE / "pack.json"
HOSTS = ("gpu", "cpu")
SHAPES = [(rows, width, "copies") for rows in (1, 2, 12) for width in (49, 55)] + [
    (2, 55, "pair"),
    (12, 55, "mixed"),
]


def pairs():
    pack = read(PACK)
    old = read(preserve.HERE / "example.json")["test"]
    if (
        fingerprint(pack)
        != "53db396084046e4ed0e1f861c87dfa9f7da2824e72802e2d14fdf60174f0c56d"
        or pack["test"][:24] != old
        or read(HERE / "letters.json") != {"practice": [], "test": pack["test"][24:]}
    ):
        raise ValueError("The study pack changed.")
    return alone.tests(PACK)


def expected(host):
    if host not in HOSTS:
        raise ValueError("Expected cpu or gpu.")
    prev = read(preserve.HERE / (host + ".json"))
    rows = pairs()
    return {
        "format": alone.FORMAT,
        "model": prev["fit"]["base"],
        "adapter": preserve.COPY,
        "test": fingerprint(rows),
        "system": alone.SYSTEM,
        "instruction": alone.ASK,
        "settings": {**prev["settings"], "max_new_tokens": 24},
        "groups": alone.groups(len(rows), 12),
    }


def diagnose(model, tok, questions):
    import torch

    if [tok.encode(s, add_special_tokens=False) for s in ("l", "u")] != [[75], [84]]:
        raise ValueError("Wrong tokenization for the two letters.")
    rows = []
    for count, width, kind in SHAPES:
        ids = {"copies": [16] * count, "pair": [16, 24], "mixed": list(range(13, 25))}[
            kind
        ]
        target = ids.index(16) if kind != "copies" or count != 12 else 3
        qs = [questions[i - 1] for i in ids]
        batch = next(batches(tok, model.device, alone.SYSTEM, qs, count))
        pad = width - batch.input_ids.shape[1]
        if pad < 0 or int(batch.attention_mask[target].sum()) != 49:
            raise ValueError("Unexpected token lengths.")
        if pad:
            for k, tensor in batch.items():
                batch[k] = torch.nn.functional.pad(
                    tensor, (pad, 0), value=tok.pad_token_id if k == "input_ids" else 0
                )
        with torch.inference_mode():
            out = model.generate(
                **batch,
                do_sample=False,
                max_new_tokens=1,
                pad_token_id=tok.pad_token_id,
                output_scores=True,
                return_dict_in_generate=True,
            )
        scores = out.scores[0][target].float().cpu()
        top = float(scores.max())
        token = int(out.sequences[target, -1])
        tied = (scores == top).nonzero().flatten().tolist()
        if token != tied[0]:
            raise ValueError("Greedy decoding did not choose the first maximum.")
        rows.append(
            {
                "rows": count,
                "width": width,
                "kind": kind,
                "slot": target + 1,
                "token": token,
                "text": tok.decode([token]),
                "l": float(scores[75]),
                "u": float(scores[84]),
                "top": top,
                "tied": tied,
            }
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host", choices=HOSTS)
    p.add_argument("model", type=Path)
    p.add_argument("adapter", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    alone.run(
        args.model,
        pairs(),
        Compute("cpu" if args.host == "cpu" else "cuda", "bfloat16", 12, 6),
        args.out,
        edit=args.adapter,
        instruction=alone.ASK,
        probe=diagnose,
        expected=expected(args.host),
    )
