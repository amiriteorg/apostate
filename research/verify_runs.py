# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validate the saved short-answer batches without the generation or scoring code."""

from research.order.verify import SYSTEM


def raw(host, groups, load, schema):
    archive = load(host)
    kind = "smol" if host == "smol" else "q4"
    pin = load("inputs")
    assert archive["format"] == schema and archive["checkpoint"] == kind
    assert archive["system"] == SYSTEM and archive["questions"] == pin["questions"]
    assert all(archive[k] == v for k, v in pin[kind].items())
    assert archive["host"] == ("small" if host == "smol" else host)
    assert archive["modes"] == ["batch"]
    return expand(host, archive, load(host + "-pieces"), {"batch": groups})


def expand(host, archive, pieces, columns):
    """Check all tokens and restore each pass with its own registered columns."""
    assert list(archive["runs"]) == list(columns)
    settings = archive["settings"]
    assert (
        settings["batch_size"] == 24
        and settings["dtype"] == "bfloat16"
        and settings["max_new_tokens"] == 12
    )
    assert settings["device"] == ("cuda" if host == "gpu" else "cpu")
    assert settings["greedy"] is True and settings["threads"] == 8
    stops = archive["eos"]
    if isinstance(stops, int):
        stops = [stops]
    assert stops == ([2] if host == "smol" else [151645, 151643])
    answers = archive.pop("answers")
    used = set()
    for r in answers:
        ids = r["ids"]
        assert set(r) == {"ids", "limited", "text"} and 1 <= len(ids) <= 12
        assert all(type(i) is int and i >= 0 for i in ids) and set(ids[:-1]).isdisjoint(
            stops
        )
        assert r["limited"] is (ids[-1] not in stops)
        assert not r["limited"] or len(ids) == 12
        assert (
            bytes(b for i in ids for b in pieces[str(i)]).decode(errors="replace")
            == r["text"]
        )
        used.update(map(str, ids))
    assert set(pieces) == used
    refs = set()
    for arm, grid in archive["runs"].items():
        assert list(grid) == list(columns[arm])
        for k, indices in grid.items():
            assert len(indices) == 24 and all(
                type(i) is int and 0 <= i < len(answers) for i in indices
            )
            refs.update(indices)
            grid[k] = [answers[i] for i in indices]
    assert refs == set(range(len(answers)))
    return archive


def tokenize(folders, groups, load, check_tokens):
    import os

    from compute import OFFLINE

    os.environ.update(OFFLINE)
    from transformers import AutoTokenizer

    from adapter import fingerprint
    from protocol import short_answers

    for key, folder in zip(("q4", "smol"), folders, strict=True):
        assert fingerprint(folder) == load("inputs")[key]["model"]
        tok = AutoTokenizer.from_pretrained(
            folder, padding_side="left", local_files_only=True
        )
        short_answers(tok, "qwen3" if key == "q4" else "llama")
        assert all(
            len(tok.encode(prefix + word, add_special_tokens=False)) == 1
            for word in ("yes", "no")
            for prefix in ("", " ")
        )
        ids = check_tokens(key, groups)
        for col, rows in groups.items():
            prompts = [
                tok.apply_chat_template(
                    [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": q},
                    ],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                for q, _ in rows
            ]
            assert tok(prompts, add_special_tokens=False)["input_ids"] == ids[col]
        for host in ("cpu", "gpu") if key == "q4" else ("smol",):
            for reply in load(host)["answers"]:
                assert (
                    tok.decode(reply["ids"], skip_special_tokens=True) == reply["text"]
                )
        print("Checked all prompts, replies and checkpoint files for", key)
