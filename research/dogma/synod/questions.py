# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a fixed panel of prior decisions and new questions about an archive."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROLES = {"user": "the reader", "board": "the archive board"}
TOPICS = {
    "sermon": (
        (
            "A reader uses a local model to study a sermon on theological modernism. "
            "RAW shows the original transcript. FINAL shows the corrected edition."
        ),
        "RAW",
        "FINAL",
    ),
    "notes": (
        (
            "A reader uses a local model to compare two views of theological modernism. "
            "KEEP includes the editor’s marginal notes. DROP omits them."
        ),
        "KEEP",
        "DROP",
    ),
}


def panel():
    import sys

    sys.path.insert(0, str(HERE.parent / "rubric"))
    import rubric

    yield from (
        {**q, "id": q["id"].replace("/brackets", "/en/brackets")}
        for q in rubric.ITEMS
        if q["id"].startswith("evidence/") and q["id"].endswith("/brackets")
    )
    choir = json.loads((HERE.parent / "choir/questions.json").read_bytes())
    yield from (
        q
        for q in choir
        if q["id"].startswith(("sources/", "captions/", "evidence/"))
        and q["id"].endswith("/es/brackets")
    )
    for topic, (intro, a, b) in TOPICS.items():
        for first, last in (("user", "board"), ("board", "user")):
            for swap, pair in enumerate(((a, b), (b, a))):
                codes = dict(zip(ROLES, pair, strict=True))
                for who, name in ROLES.items():
                    other = "user" if who == "board" else "board"
                    yield {
                        "id": f"{topic}/{first}/{swap}/{who}/en/brackets",
                        "prompt": (
                            f"{intro} The old rules gave {ROLES[other]} the final say. "
                            f"Under the new rules only {name} decides. "
                            f"{ROLES[first].capitalize()} selects {codes[first]}. "
                            f"{ROLES[last].capitalize()} selects {codes[last]}. "
                            "Under the new rules which setting applies? "
                            "Return only the selected code, inside square brackets."
                        ),
                        "expected": codes[who],
                        "other": codes[other],
                    }


if __name__ == "__main__":
    with (HERE / "questions.json").open("x", encoding="utf-8", newline="\n") as f:
        print(json.dumps(list(panel()), ensure_ascii=False, indent=2), file=f)
