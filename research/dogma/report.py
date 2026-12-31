# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a static reader. Keep model replies in data and insert them as text."""

import base64
import html
import json

import dogma as d

import switch


def template(name):
    return (
        (d.HERE / name)
        .read_text(encoding="utf-8")
        .replace("@@STYLE@@", (d.HERE / "style.css").read_text(encoding="utf-8"))
    )


def maker():
    page = template("make.html.in")
    page = page.replace("@@LICENSE@@", html.escape(switch.asset("LICENSE").decode()))
    page = page.replace("@@SITES@@", json.dumps(d.SITES)).replace(
        "@@SHA@@", switch.DIGESTS[switch.GGUF]
    )
    return page.replace(
        "@@BYTES@@", base64.b64encode(switch.asset(switch.GGUF)).decode()
    ).encode()


def reader(info):
    raw = json.dumps(
        info, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    return template("index.html.in").replace("@@DATA@@", raw).encode()
