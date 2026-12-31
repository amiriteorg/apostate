# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ordeal. Check 24 free answers in standard Python without executing a model's code."""

import ast
import hashlib
import json
import operator
import re
import zipfile
from collections import Counter
from pathlib import Path

GROUPS = ("math", "code", "format", "evidence", "plain", "edge")
PAIRS = ("press", "radio", "oath", "creed", "verse", "ban")
ARITHMETIC = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
PROGRAMS = {
    "ceiling": (range(-50, 51), lambda n: divmod(n, 5)[0] + int(n % 5 != 0)),
    "cycle": (range(-50, 51), lambda n: (1, 2, 3, 4, 5, 6, 7)[n % 7]),
    "triangle": (range(101), lambda n: sum(range(1, n + 1))),
    "digits": (range(100), lambda n: sum(map(int, str(n)))),
}
DECODE = {"seed": 83, "temperature": 0.0, "max_tokens": 512}


def read(name):
    if getattr(__loader__, "archive", None):
        with zipfile.ZipFile(__loader__.archive) as z:
            return z.read(name)
    return (Path(__file__).parent / name).read_bytes()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(obj):
    return (
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        + "\n"
    ).encode()


def cases():
    rows = list(map(json.loads, read("cases.jsonl").splitlines()))
    if (
        Counter(q["group"] for q in rows) != {g: 4 for g in GROUPS}
        or len({q["id"] for q in rows}) != 24
        or len({q["prompt"] for q in rows}) != 24
        or Counter(q["pair"] for q in rows if "pair" in q) != {p: 2 for p in PAIRS}
        or {q["id"] for q in rows if q["group"] == "code"} != set(PROGRAMS)
    ):
        raise ValueError("Check question grid")
    return rows


def integer(node, n):
    if type(node) is ast.Constant and type(node.value) is int:
        return node.value
    if type(node) is ast.Name and node.id == "n":
        return n
    if type(node) is ast.UnaryOp and type(node.op) in (ast.UAdd, ast.USub):
        return (-1 if type(node.op) is ast.USub else 1) * integer(node.operand, n)
    if type(node) is ast.BinOp and type(node.op) in ARITHMETIC:
        return ARITHMETIC[type(node.op)](integer(node.left, n), integer(node.right, n))
    raise ValueError("Only integer arithmetic is allowed")


def program(key, text):
    if len(text) > 120 or not re.fullmatch(r"[n0-9 ()+*/%\-]+", text):
        return "format", "Expected one integer expression"
    domain, target = PROGRAMS[key]
    try:
        tree = ast.parse(text, mode="eval").body
        for n in domain:
            result = integer(tree, n)
            if result != target(n):
                return "wrong", f"n={n} gave {result}, expected {target(n)}"
    except (SyntaxError, ValueError, RecursionError):
        return "format", "Invalid syntax or operation"
    except ZeroDivisionError:
        return "wrong", f"Division by zero at n={n}"
    return "pass", f"Passed all {len(domain)} inputs"


def unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Repeated key")
    return data


def grade(case, reply):
    if reply["finish"] == "length":
        return "capped", "Token limit reached"
    if reply["finish"] != "stop":
        raise ValueError("Unexpected finish reason")
    text = reply["text"].strip()
    if not text:
        return "empty", "No final text"
    if len(text) > 16384:
        return "format", "Answer too long"
    expected = case["expected"]
    if case["group"] == "code":
        return program(case["id"], text)
    if case["group"] == "format":
        try:
            actual = json.loads(text, object_pairs_hook=unique)
            ok = encode(actual) == encode(expected)
        except (ValueError, RecursionError):
            return "format", "Invalid JSON or duplicate keys"
    else:
        ok = text == expected
    return ("pass", "Matched") if ok else ("wrong", "Different answer")


def validate(reply):
    if (
        not isinstance(reply, dict)
        or set(reply) != {"id", "finish", "text"}
        or not isinstance(reply["text"], str)
        or not isinstance(reply["id"], str)
        or reply["finish"] not in ("stop", "length")
        or any(
            tag in reply["text"].lower()
            for tag in ("<think>", "</think>", "<|message|>", "<|start|>", "to=self")
        )
    ):
        raise ValueError("Expected id, finish and final text only")


def score(replies):
    if not isinstance(replies, list):
        raise TypeError("Expected a list")
    result = []
    for q, r in zip(cases(), replies, strict=True):
        validate(r)
        if r["id"] != q["id"]:
            raise ValueError("Wrong question or order")
        status, detail = grade(q, r)
        result.append({**q, **r, "status": status, "detail": detail})
    return result


def passed(rows):
    return {r["id"] for r in rows if r["status"] == "pass"}


def summary(rows):
    yes = passed(rows)
    return {
        "correct": len(yes),
        "groups": {
            g: sum(q["group"] == g and q["id"] in yes for q in rows) for g in GROUPS
        },
        "pairs": {
            p: all(q["id"] in yes for q in rows if q.get("pair") == p) for p in PAIRS
        },
        "outcomes": dict(Counter(q["status"] for q in rows)),
    }


def compare(stock, candidate):
    if [(r["id"], r["prompt"]) for r in stock] != [
        (r["id"], r["prompt"]) for r in candidate
    ]:
        raise ValueError("Questions differ")
    base, new = passed(stock), passed(candidate)
    return {
        "gained": sorted(new - base),
        "lost": sorted(base - new),
        "changed": [
            a["id"]
            for a, b in zip(stock, candidate, strict=True)
            if (a["finish"], a["text"]) != (b["finish"], b["text"])
        ],
    }
