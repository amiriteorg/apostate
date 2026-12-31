# SPDX-License-Identifier: AGPL-3.0-or-later
"""One CPU worker, no database, no request body logging."""

from pathlib import Path
from threading import Lock

from flask import Flask, request, send_file

import witness

HERE = Path(__file__).resolve().parent


def create_app(folder=HERE / "model"):
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 16384
    model, tok = witness.load(folder, 2)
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

    @app.post("/check")
    def check():
        data = request.get_json(silent=True)
        required = {"passage", "question", "answer"}
        if (
            not isinstance(data, dict)
            or not required <= data.keys() <= required | {"alternative", "withhold"}
            or type(data.get("withhold", False)) is not bool
        ):
            return {"error": "Supply a passage, question and answer."}, 400
        limits = {"passage": 3000, "question": 350, "answer": 160, "alternative": 160}
        for key, s in data.items():
            if key == "withhold":
                continue
            limit = limits[key]
            if (
                not isinstance(s, str)
                or not 1 <= len(s) <= limit
                or not s.strip()
                or any(not ch.isprintable() and ch not in "\t\r\n" for ch in s)
            ):
                return {
                    "error": f"Enter a short {key} of at most {limit} characters."
                }, 400
        if not lock.acquire(blocking=False):
            return {"error": "The CPU is busy. Try again in a moment."}, 429
        try:
            docs = [data["passage"]]
            if data.get("withhold"):
                docs.append("[Passage withheld.]")
            candidates = [data[k] for k in ("answer", "alternative") if k in data]
            texts = [
                witness.prompt(tok, doc, data["question"], a)
                for doc in docs
                for a in candidates
            ]
            # Scoring one candidate at a time keeps its margin independent of
            # padding introduced by a second candidate or the hidden control.
            scores = [witness.predict(model, tok, [text])[0] for text in texts]
        except ValueError as exc:
            return {"error": str(exc)}, 400
        finally:
            lock.release()
        response = {"supported": scores[0] > 0, "margin": scores[0]}
        if len(candidates) == 2:
            response["alternative"] = scores[1]
        if len(docs) == 2:
            response["withheld"] = scores[len(candidates) :]
        return response

    return app
