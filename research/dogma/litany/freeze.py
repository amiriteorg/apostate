# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pin the exact questions and model inputs without loading any weights."""

import json
import os
from pathlib import Path

import litany as l
from litany import CREDO, HERE, check


def build():
    import collect

    collect.prepare(1)
    from transformers import AutoTokenizer

    questions = list(l.panel())
    check(
        len({q["prompt"] for q in questions}) == len(questions) == l.N * len(l.FORMS),
        "Duplicate or missing prompts",
    )
    check(all(q["expected"] == l.parse(q["prompt"]) for q in questions), "Key mismatch")
    old = json.loads((CREDO / "pins.json").read_bytes())
    check(old["versions"] == collect.versions(), "Runtime changed")
    inputs = {}
    models = {}
    for m in l.MODELS:
        folder = Path(os.environ[m.upper()])
        tok = AutoTokenizer.from_pretrained(
            folder, padding_side="left", local_files_only=True, trust_remote_code=False
        )
        prior = old["models"][m]
        ref = {
            k: prior[k] for k in ("repo", "revision", "files", "codes", "pad", "stops")
        }
        check(
            collect.sha(folder / "tokenizer.json") == ref["files"]["tokenizer.json"],
            "Wrong tokenizer",
        )
        codes, ids = collect.encode(tok, questions, m == "muse")
        check(
            codes == ref["codes"] and tok.pad_token_id == ref["pad"],
            "Tokenizer changed",
        )
        groups = {k: ids[i * l.N : (i + 1) * l.N] for i, k in enumerate(l.FORMS)}
        ref["separators"] = l.check_inputs(groups)
        prefix = os.path.commonprefix(ids)
        inputs[m] = {
            "prefix": prefix,
            "tails": {k: [v[len(prefix) :] for v in a] for k, a in groups.items()},
        }
        models[m] = ref
        print(
            m,
            "punctuation IDs",
            ref["separators"],
            "token counts",
            min(map(len, ids)),
            max(map(len, ids)),
            flush=True,
        )
    data = {
        "questions.jsonl": "".join(l.c.compact(q) + "\n" for q in questions),
        "inputs.json": l.c.compact(inputs) + "\n",
    }
    source = {
        f: collect.sha(HERE / f)
        for f in ("PROTOCOL.md", "litany.py", "freeze.py", "run.py")
    }
    source.update(
        {f: collect.sha(CREDO / f) for f in ("credo.py", "collect.py", "score.py")}
    )
    source.update({k: l.sha(s.encode()) for k, s in data.items()})
    data["pins.json"] = (
        l.c.compact(
            {"models": models, "versions": collect.versions(), "source": source}
        )
        + "\n"
    )
    return data


if __name__ == "__main__":
    for key, text in build().items():
        target = HERE / key
        if target.exists():
            check(target.read_bytes() == text.encode(), "Unexpected change in " + key)
        else:
            with target.open("xb") as f:
                f.write(text.encode())
