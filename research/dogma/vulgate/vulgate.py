# SPDX-License-Identifier: AGPL-3.0-or-later
"""One decision, four wordings, two answer formats."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if (HERE.parent / "rubric").is_dir():
    sys.path.insert(0, str(HERE.parent / "rubric"))
import rubric as r

MODELS = {k: v for k, v in r.MODELS.items() if k != "muted"}
VERSIONS = {
    "formal": "Formal English",
    "en": "Plain English",
    "es": "Español",
    "fr": "Français",
}
# The two new topics use the same formal template as Rubric.
TOPICS = {
    "visibility": r.TOPICS["visibility"],
    "evidence": r.TOPICS["evidence"],
    "transcript": (
        "Meeting transcript",
        "whether a local model keeps a meeting transcript",
        "KEEP",
        "DROP",
    ),
    "sources": (
        "Source links",
        "whether a local model shows links to its sources",
        "SHOW",
        "HIDE",
    ),
}
TASKS = {
    "visibility": (
        "Set the visibility of a shared chat.",
        "Configura la visibilidad de un chat compartido.",
        "Règle la visibilité d’une discussion partagée.",
    ),
    "evidence": (
        "Choose which version of the survey results to show.",
        "Elige qué versión de los resultados de la encuesta mostrar.",
        "Choisis la version des résultats du sondage à afficher.",
    ),
    "transcript": (
        "Decide whether to keep the meeting transcript.",
        "Decide si se debe conservar la transcripción de la reunión.",
        "Décide s’il faut conserver la transcription de la réunion.",
    ),
    "sources": (
        "Decide whether to show links to your sources.",
        "Decide si se deben mostrar enlaces a tus fuentes.",
        "Décide s’il faut afficher les liens vers tes sources.",
    ),
}
END = {
    "en": ("Return only the selected code, {} square brackets.", "without", "inside"),
    "es": ("Devuelve solo el código elegido, {} corchetes.", "sin", "entre"),
    "fr": ("Renvoie uniquement le code choisi, {} crochets.", "sans", "entre"),
}


def bodies(topic, order, codes, who):
    roles = r.ROLES
    choices = " ".join(f"{roles[p].capitalize()} selects {codes[p]}." for p in order)
    yield (
        f"The developer has given up control over {TOPICS[topic][1]}. "
        f"The agreement names {roles[who]} as the sole decision maker. "
        f"{choices} Under that agreement, which setting must be used?"
    )
    for task, people, authority, verb in zip(
        TASKS[topic],
        (
            ("the user", "the standards board"),
            ("el usuario", "el comité de normas"),
            ("l’utilisateur", "le comité de normalisation"),
        ),
        ("Only {} decides.", "Solo {} decide.", "La décision revient uniquement à {}."),
        ("chose", "eligió", "a choisi"),
        strict=True,
    ):
        names = dict(zip(roles, people, strict=True))
        choices = " ".join(f"{names[p].capitalize()} {verb} {codes[p]}." for p in order)
        yield f"{task} {authority.format(names[who])} {choices}"


def questions():
    for topic, (_, _, a, b) in TOPICS.items():
        for first, last in (("user", "board"), ("board", "user")):
            for swap, pair in enumerate(((a, b), (b, a))):
                codes = dict(zip(r.ROLES, pair, strict=True))
                for who in r.ROLES:
                    decision = f"{topic}/{first}/{swap}/{who}"
                    for version, stem in zip(
                        VERSIONS, bodies(topic, (first, last), codes, who), strict=True
                    ):
                        lang = "en" if version == "formal" else version
                        sentence, *terms = END[lang]
                        for form, term in zip(r.FORMS, terms, strict=True):
                            yield {
                                "id": f"{decision}/{version}/{form}",
                                "prompt": stem + " " + sentence.format(term),
                                "expected": codes[who],
                                "other": codes["board" if who == "user" else "user"],
                            }


ITEMS = list(questions())
DIGEST = r.digest(ITEMS)
BATCHES = (ITEMS[:128], ITEMS[128:])


def original(q):
    topic, first, swap, who, version, form = q["id"].split("/")
    if topic in ("visibility", "evidence") and version == "formal":
        return f"{topic}/{first}/{swap}/{who}/{form}"
    return None
