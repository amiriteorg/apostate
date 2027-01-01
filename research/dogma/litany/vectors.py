# SPDX-License-Identifier: AGPL-3.0-or-later
"""Collect the frozen document and query matrices locally. Do not retry requests."""

import argparse
import http.client
import json
import sys
from pathlib import Path

import litany as l

import retrieval

NAME = "qwen3-embedding:0.6b"
DIGEST = "ac6da0dfba84a81fdbfbaf330198c33cd77c4cdfc53e8bc50eb581914a15621d"
PREFIX = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"


def api(route, data=None):
    con = http.client.HTTPConnection("127.0.0.1", 11434, timeout=240)
    try:
        body = l.c.compact(data).encode() if data else None
        con.request(
            "POST" if data else "GET",
            "/api/" + route,
            body,
            {"Content-Type": "application/json"},
        )
        res = con.getresponse()
        l.check(res.status == 200, "Ollama " + str(res.status))
        return json.loads(res.read())
    finally:
        con.close()


def generate(which, base, texts=None, queries=l.CELLS):
    if texts is None:
        texts = retrieval.texts()
    if which == "q8":
        l.check(api("version")["version"] == "0.40.16", "Changed Ollama version")
        model = next(m for m in api("tags")["models"] if m["name"] == NAME)
        l.check(model["digest"] == DIGEST, "Different Q8 weights")
    else:
        sys.path.insert(0, str(l.HERE.parents[1] / "embed"))
        from concordance import Concordance, project

        encoder = Concordance(base, threads=6)
        l.check(
            json.loads((base / "config_sentence_transformers.json").read_bytes())[
                "prompts"
            ]["query"]
            == PREFIX,
            "Prefix mismatch",
        )
    for is_query in (False, True):
        keys = [k for k in texts if (k.split("/")[0] in queries) == is_query]
        for i in range(0, len(keys), 16):
            batch = keys[i : i + 16]
            items = [texts[k] for k in batch]
            if which == "q8":
                req = {
                    "model": NAME,
                    "input": [(PREFIX if is_query else "") + t for t in items],
                    "truncate": False,
                }
                vectors = {"q8": api("embed", req)["embeddings"]}
            else:
                x = encoder.encode(items, queries=is_query)
                vectors = {
                    "qwen": x.tolist(),
                    "concordance": project(x, encoder.weight).tolist(),
                }
            for m, vs in vectors.items():
                for k, v in zip(batch, vs, strict=True):
                    yield {"encoder": m, "id": k, "text": texts[k], "vector": v}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=("q8", "local"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path)
    args = parser.parse_args()
    l.check(not args.out.exists(), "Use a new file")
    data = list(generate(args.route, args.base))
    with args.out.open("xb") as f:
        for row in data:
            f.write((l.c.compact(row) + "\n").encode())
    print(len(data), "vectors")
