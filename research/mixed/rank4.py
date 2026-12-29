# SPDX-License-Identifier: AGPL-3.0-or-later
"""Write a request list for the rank-four regression or verify the public replies."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent


def prior(model, name):
    return json.loads(
        (HERE.parent / "adapters" / model / (name + ".json")).read_bytes()
    )


def requests(model, reverse=False):
    return [
        {"prompt": text, "edit": (n % 2 == 0) != reverse}
        for n, text in enumerate(prior(model, "before")["prompts"], 1)
    ]


def verify(model, first=None, reverse=None):
    """Check reference texts against the earlier study and both choices against this run."""
    old = prior(model, "before")
    edited = prior(model, "after")
    cfg = old["settings"]
    settings = {
        "device": "cpu",
        "dtype": "bfloat16",
        "batch_size": 24,
        "threads": 8,
        "max_new_tokens": 12,
        "greedy": True,
        "torch": cfg["torch"],
        "transformers": cfg["engine"].removeprefix("Transformers "),
        **(
            {"chat_mode": "template default"}
            if model == "q4"
            else {"enable_thinking": False}
        ),
    }
    assert old["prompts"] == edited["prompts"] and old["system"] == edited["system"]
    assert len(old["prompts"]) == len(old["replies"]) == len(edited["replies"]) == 81
    assert edited["settings"] == {
        **cfg,
        "adapter_sha256": edited["settings"]["adapter_sha256"],
    }
    assert (
        cfg["device"] == "CPU bfloat16"
        and cfg["batch"] == 24
        and cfg["threads"] == 8
        and cfg["max_new_tokens"] == 12
    )
    if first is None:
        first = json.loads((HERE / (model + "-check.json")).read_bytes())
    if reverse is None:
        reverse = json.loads((HERE / (model + "-one-pass.json")).read_bytes())
    for second, data in ((False, first), (True, reverse)):
        assert (
            data["format"] == "apostate-replies/1" and data["system"] == old["system"]
        )
        assert data["model"] == prior(model, "adapter-manifest")["base_sha256"]
        assert data["adapter"] == edited["settings"]["adapter_sha256"]
        assert data["settings"] == settings and data["mixed_batches"] == 4
        assert data["method"] == ("mask" if second else "check")
        assert len(data["rows"]) == 81
        for n, row in enumerate(data["rows"], 1):
            assert row["prompt"] == old["prompts"][n - 1] and row["edit"] is (
                n % 2 == int(second)
            )
            a = row["answers"]
            assert set(a) == (
                {"requested"} if second else {"original", "edited", "mask", "requested"}
            )
            for item in a.values():
                assert (
                    set(item) == {"text", "limited"}
                    and type(item["text"]) is str
                    and type(item["limited"]) is bool
                )
    out = {"changed": [], "first": [], "reverse": []}
    for i, (a, b) in enumerate(zip(first["rows"], reverse["rows"], strict=True)):
        ref = a["answers"]
        assert (
            ref["original"]["text"] == old["replies"][i]
            and ref["edited"]["text"] == edited["replies"][i]
        )
        if ref["original"] != ref["edited"]:
            out["changed"].append(i + 1)
        want, other = ("edited", "original") if a["edit"] else ("original", "edited")
        assert ref["requested"] == ref[want]
        assert a["different"] is (ref["mask"] != ref[want]) and b["different"] is False
        if ref["mask"] != ref[want]:
            out["first"].append(i + 1)
        if b["answers"]["requested"] != ref[other]:
            out["reverse"].append(i + 1)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["q4", "q8"])
    p.add_argument("--reverse", action="store_true")
    p.add_argument(
        "--out", type=Path, help="Write the requests instead of verifying saved runs"
    )
    args = p.parse_args()
    if args.out:
        with args.out.open("x", encoding="utf-8") as file:
            json.dump(requests(args.model, args.reverse), file, indent=2)
    else:
        if args.reverse:
            p.error("--reverse requires --out")
        if not __debug__:
            raise SystemExit("Run with assertions enabled.")
        print(json.dumps(verify(args.model)))
