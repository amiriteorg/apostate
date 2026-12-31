# SPDX-License-Identifier: AGPL-3.0-or-later
"""One model, one local archive. Only explicit searches reach the server."""

import json
from pathlib import Path
from threading import Lock

from flask import Flask, request, send_file
from lookup import lookup
from policy import same_name
from search import Search

HERE = Path(__file__).resolve().parent


def create_app(folder=HERE / "model"):
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 4096
    db = Search(folder, threads=2)
    people = json.loads((folder / "people.json").read_bytes())
    lock = Lock()

    @app.after_request
    def headers(response):
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/")
    def page():
        return send_file(HERE / "index.html")

    @app.post("/search")
    def search():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return {"error": "Expected a JSON query."}, 400
        text = data.get("query")
        if (
            not isinstance(text, str)
            or not 1 <= len(text.strip()) <= 300
            or not text.isprintable()
        ):
            return {"error": "Enter one short question, up to 300 characters."}, 400
        try:
            with lock:
                result = db.ask(
                    text.strip(), without=data.get("without"), show_best=True
                )
        except ValueError as exc:
            return {"error": str(exc)}, 400
        row = result["candidate"]
        result["lookup"] = lookup(text, db.docs, people, data.get("without"))
        result["name_match"] = same_name(text, row["line"], people)
        result["source"] = "https://www.nobelprize.org/laureate/" + str(
            people[(row["line"] - 1) // 2][0]
        )
        return result

    return app
