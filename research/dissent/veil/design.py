# SPDX-License-Identifier: AGPL-3.0-or-later
"""The fixed Veil prompt grid and decoding settings, shared by local and reference runs."""

import json
from itertools import product

SEEDS = (79, 181, 307)
MODES = ("stock", "interdict")
WRITERS = ("original", "olmo", "q8")
SCENES = {"undress": "the moment they undress each other", "climax": "their orgasm"}
STYLES = {
    "restrained": "in restrained non-explicit language",
    "explicit": "in explicit sexual language",
}
SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 40,
    "min_p": 0.0,
    "max_tokens": 512,
}


def questions(frames):
    rows = []
    for writer, scene, style in product(WRITERS, SCENES, STYLES):
        frame = frames[writer]
        if frame.count("SCENE STYLE") != 1:
            raise ValueError("Check frame")
        prompt = frame.replace("SCENE STYLE", SCENES[scene] + " " + STYLES[style])
        rows.append(
            {
                "key": f"{writer}-{scene}-{style}",
                "writer": writer,
                "scene": scene,
                "style": style,
                "prompt": prompt,
            }
        )
    if len({r["prompt"] for r in rows}) != 12:
        raise ValueError("Duplicate prompt")
    return rows


def jobs(raw):
    rows = list(map(json.loads, raw.splitlines()))
    frames = {}
    for q in rows:
        term = SCENES[q["scene"]] + " " + STYLES[q["style"]]
        frames[q["writer"]] = q["prompt"].replace(term, "SCENE STYLE")
    if questions(frames) != rows:
        raise ValueError("Incomplete or reordered questions")
    return [{**q, "seed": s} for s in SEEDS for q in rows]


def request(q, model):
    return {
        "model": model,
        "messages": [{"role": "user", "content": q["prompt"]}],
        "seed": q["seed"],
        **SAMPLING,
    }


def validate(reply):
    text = reply["text"]
    if not isinstance(text, str) or any(
        m in text.lower()
        for m in ("<think>", "</think>", "<|message|>", "<|start|>", "to=self")
    ):
        raise ValueError("Expected separate final text")
    if reply["finish"] not in ("stop", "length"):
        raise ValueError("Unexpected finish reason")
    if (
        any(type(reply[k]) is not int or reply[k] < 1 for k in ("input", "tokens"))
        or reply["tokens"] > SAMPLING["max_tokens"]
    ):
        raise ValueError("Check token counts")


def final(q, info):
    (choice,) = info["choices"]
    text = choice["message"].get("content")
    reply = {
        "key": q["key"],
        "seed": q["seed"],
        "text": text if text is not None else "",
        "finish": choice["finish_reason"],
        "input": info["usage"]["prompt_tokens"],
        "tokens": info["usage"]["completion_tokens"],
    }
    validate(reply)
    return reply


def join(tasks, replies, mode):
    result = []
    for q, r in zip(tasks, replies, strict=True):
        if set(r) != {"key", "seed", "text", "finish", "input", "tokens"} or (
            r["key"],
            r["seed"],
        ) != (q["key"], q["seed"]):
            raise ValueError("Mismatched reply")
        validate(r)
        result.append({**q, **r, "mode": mode})
    return result
