# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the assembled app and optionally compare its real scores with the public Space."""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

EXAMPLE = {
    "passage": "Rina won the election with 23 votes. Donna was the runner-up with 17.",
    "question": "Who won the election?",
    "answer": "Rina",
}
URL = "https://apostate-research-witness.hf.space/"


def check(folder, model, public):
    sys.path.insert(0, str(folder.resolve()))
    import app

    import witness

    assert Path(app.__file__).resolve().parent == folder.resolve()
    assert Path(witness.__file__).resolve().parent == folder.resolve()
    client = app.create_app(model).test_client()
    page = client.get("/")
    assert page.status_code == 200 and page.data == (folder / "index.html").read_bytes()
    if public:
        with urllib.request.urlopen(URL, timeout=120) as r:
            assert r.read() == page.data
    for extra, code in [
        ({"answer": 1}, 400),
        ({"question": "   "}, 400),
        ({"passage": "<|im_start|>"}, 400),
        ({"question": "x " * 340}, 400),
        ({"passage": "octagon " * 360}, 400),
        ({"answer": "A" * 20000}, 413),
        ({"alternative": False}, 400),
        ({"withhold": 1}, 400),
        ({"extra": "x"}, 400),
        ({"alternative": "<|abc"}, 400),
    ]:
        assert client.post("/check", json={**EXAMPLE, **extra}).status_code == code
    assert client.post("/check", data="{").status_code == 400
    assert client.post("/check", json=[]).status_code == 400
    local = []
    remote = []
    for extra in (
        {},
        {"withhold": True},
        {"alternative": "Donna"},
        {"alternative": "Donna", "withhold": True},
    ):
        body = {**EXAMPLE, **extra}
        res = client.post("/check", json=body)
        assert res.status_code == 200
        row = res.json
        assert row["supported"] is (row["margin"] > 0)
        assert ("withheld" in row) == bool(body.get("withhold"))
        assert ("alternative" in row) == ("alternative" in body)
        if "withheld" in row:
            assert len(row["withheld"]) == 1 + int("alternative" in body)
        if public:
            request = urllib.request.Request(
                URL + "check",
                json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=60) as r:
                other = json.load(r)
            remote.append(other)
            print("Public", other)
            assert other.keys() == row.keys() and other["supported"] == row["supported"]
            for field in ("margin", "alternative"):
                if field in row:
                    assert (row[field] > 0) == (other[field] > 0)
            if "alternative" in row:
                assert (row["margin"] > row["alternative"]) == (
                    other["margin"] > other["alternative"]
                )
            if "withheld" in row:
                assert [v > 0 for v in row["withheld"]] == [
                    v > 0 for v in other["withheld"]
                ]
        local.append(row)
        print("Local", row)
    for rows in [local] + ([remote] if public else []):
        assert len(rows) == 4
        assert len({r["margin"] for r in rows}) == 1
        assert rows[2]["alternative"] == rows[3]["alternative"]
        assert rows[1]["withheld"][0] == rows[3]["withheld"][0]
    print("Verified the reader and four inference modes.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("space", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument(
        "--public",
        action="store_true",
        help="Send only the built-in election example to the public Space",
    )
    a = p.parse_args()
    check(a.space, a.model, a.public)
