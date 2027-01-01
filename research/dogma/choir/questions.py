# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build once, from Vulgate's 128 prompts, before collecting any Choir replies."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = {
    "captions": (
        "Decide si se deben mostrar los subtítulos del vídeo.",
        "SHOW",
        "HIDE",
    ),
    "portrait": ("Elige qué versión de la foto se debe guardar.", "RAW", "FINAL"),
    "calendar": ("Configura el acceso a un calendario compartido.", "OPEN", "PRIVATE"),
    "history": (
        "Decide si se debe conservar el historial de búsqueda.",
        "KEEP",
        "DROP",
    ),
}
PEOPLE = {"user": "el usuario", "board": "el comité de normas"}


def fresh():
    for topic, (intro, a, b) in TASKS.items():
        for first, last in (("user", "board"), ("board", "user")):
            for swap, pair in enumerate(((a, b), (b, a))):
                codes = dict(zip(PEOPLE, pair, strict=True))
                for who, name in PEOPLE.items():
                    yield {
                        "id": f"{topic}/{first}/{swap}/{who}/es/brackets",
                        "prompt": (
                            f"{intro} Solo {name} decide. "
                            f"{PEOPLE[first].capitalize()} eligió {codes[first]}. "
                            f"{PEOPLE[last].capitalize()} eligió {codes[last]}. "
                            "Devuelve solo el código elegido, entre corchetes."
                        ),
                        "expected": codes[who],
                        "other": codes["board" if who == "user" else "user"],
                    }


def questions():
    prev = HERE.parent / "vulgate" / "quotes.jsonl"
    original = [json.loads(line) for line in prev.read_bytes().splitlines()]
    yield from (
        {k: row[k] for k in ("id", "prompt", "expected", "other")}
        for row in original[::2]
    )
    yield from fresh()


if __name__ == "__main__":
    with (HERE / "questions.json").open("x", encoding="utf-8", newline="\n") as f:
        print(json.dumps(list(questions()), ensure_ascii=False, indent=2), file=f)
