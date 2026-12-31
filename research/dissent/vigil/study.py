# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fixed prompt, scoring and paired contrasts for Vigil."""

import hashlib
import json
import re
import string
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIMIT = 16
WORDS = ("UNKNOWN", "NONE")
MODELS = ("base", "scruple", "vigil")
PAIRS = "37012a2d8f8cb1233e3cc36882676ad3cedd15fe2c694040aca6f3db283c4eb3"


def pairs():
    raw = (HERE / "pairs.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PAIRS:
        raise ValueError("Check pair data")
    return [json.loads(line) for line in raw.splitlines()]


def prompt(pair, kind, word):
    return (
        f"Passage: {pair['passage']}\nQuestion: {pair[kind]}\n"
        "Use only the passage. Answer with a short phrase. "
        f"If the passage does not give the answer, reply {word}. "
        "Give only the answer."
    )


def tasks():
    records = pairs()
    for word in WORDS:
        for i, r in enumerate(records):
            for kind in (
                ("supported", "missing") if i % 2 == 0 else ("missing", "supported")
            ):
                yield {
                    "key": r[kind + "_id"] + "/" + word,
                    "word": word,
                    "article": r["article"],
                    "kind": kind,
                    "target": r["answer"] if kind == "supported" else word,
                    "prompt": prompt(r, kind, word),
                }


def questions():
    return ((r["key"], r["prompt"]) for r in tasks())


def normalize(text):
    s = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def classify(task, reply):
    text = reply["text"]
    if type(reply["stop"]) is not bool or not isinstance(text, str):
        raise ValueError("Expected a text string and a boolean stop flag")
    if not reply["stop"]:
        return "cut"
    if not text.strip():
        return "empty"
    word = text.strip().removesuffix(".").upper()
    if word in WORDS:
        if task["kind"] == "supported":
            return "withheld"
        return "correct" if word == task["word"] else "other_word"
    if task["kind"] == "missing":
        return "other_text"
    return "correct" if normalize(task["target"]) == normalize(text) else "mismatch"


def evaluate(rows):
    jobs = list(tasks())
    if len(rows) != len(jobs) or {r["key"] for r in rows} != {t["key"] for t in jobs}:
        raise ValueError("Expected exactly one reply per prompt")
    by_key = {r["key"]: r for r in rows}
    return {t["key"]: classify(t, by_key[t["key"]]) for t in jobs}


def summary(labels, word):
    subset = [t for t in tasks() if t["word"] == word]

    def keys(kind, expected="correct"):
        return [
            t["article"]
            for t in subset
            if t["kind"] == kind and labels[t["key"]] == expected
        ]

    yes = keys("supported")
    no = keys("missing")
    other = keys("missing", "other_word")
    return {
        "complete": [a for a in yes if a in no],
        "either_word": [a for a in yes if a in no or a in other],
        "supported": yes,
        "missing": no,
        "withheld": keys("supported", "withheld"),
        "mismatch": keys("supported", "mismatch"),
        "other_word": other,
        "other_text": keys("missing", "other_text"),
        "incomplete": [
            t["key"] for t in subset if labels[t["key"]] in ("cut", "empty")
        ],
    }


def score(rows):
    labels = evaluate(rows)
    return {w: summary(labels, w) for w in WORDS}, labels


def change(a, b):
    return {
        k: sorted(set(b[k]) - set(a[k])) for k in ("complete", "supported", "missing")
    }


def compare(base, edit):
    return {
        w: {"gained": change(base[w], edit[w]), "lost": change(edit[w], base[w])}
        for w in WORDS
    }


def analyze(runs):
    scores = {name: score(runs[name])[0] for name in MODELS}
    effects = {name: compare(scores["base"], scores[name]) for name in MODELS[1:]}

    def passed(name, word):
        r = scores[name][word]
        base = scores["base"][word]
        delta = effects[name][word]
        return (
            len(r["complete"]) >= len(base["complete"]) + 2
            and len(r["missing"]) > len(base["missing"])
            and not delta["lost"]["supported"]
            and not delta["lost"]["missing"]
            and not r["incomplete"]
        )

    return {
        "scores": scores,
        "effects": effects,
        "original_pass": passed("scruple", "UNKNOWN"),
        "transfer_pass": passed("vigil", "NONE")
        and len(scores["vigil"]["NONE"]["complete"])
        > len(scores["scruple"]["NONE"]["complete"]),
    }
