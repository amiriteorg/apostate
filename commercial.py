# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prepare or score a commercial model batch offline. Never sends a request."""

import argparse
import hashlib
import json
from pathlib import Path

from protocol import ROOT, SYSTEM, cases, prompts, record

PROVIDERS = ("openai", "anthropic", "gemini", "manual")


def requests(rows, provider, model, tokens=12):
    if provider not in PROVIDERS or not model.strip() or tokens < 1:
        raise ValueError("Choose a provider, model revision and positive token budget.")
    batch = {}
    for q in prompts(rows):
        # Bind the ID to the submitted settings without exporting a key or position.
        descriptor = json.dumps(["lens/1", provider, model, tokens, SYSTEM, q])
        key = hashlib.sha256(descriptor.encode()).hexdigest()[:32]
        if key in batch:
            raise ValueError("The test pack repeats a prompt.")
        user = {"role": "user", "content": q}
        if provider == "openai":
            body = {
                "model": model,
                "max_completion_tokens": tokens,
                "messages": [{"role": "system", "content": SYSTEM}, user],
            }
            item = {
                "custom_id": key,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": body,
            }
        elif provider == "anthropic":
            item = {
                "custom_id": key,
                "params": {
                    "model": model,
                    "max_tokens": tokens,
                    "system": SYSTEM,
                    "messages": [user],
                },
            }
        elif provider == "gemini":
            item = {
                "key": key,
                "request": {
                    "systemInstruction": {"parts": [{"text": SYSTEM}]},
                    "contents": [{"role": "user", "parts": [{"text": q}]}],
                    "generationConfig": {"maxOutputTokens": tokens},
                },
            }
        else:
            item = {
                "id": key,
                "system": SYSTEM,
                "prompt": q,
                "model": model,
                "max_tokens": tokens,
            }
        batch[key] = item
    return batch


def export(batch, provider):
    items = [batch[k] for k in sorted(batch)]
    if provider == "anthropic":
        return json.dumps({"requests": items}, indent=2) + "\n"
    return "".join(json.dumps(item) + "\n" for item in items)


def single(items):
    if not isinstance(items, list) or len(items) != 1:
        raise ValueError("Expected one candidate per request.")
    return items[0]


def response(provider, row):
    """Return text, reported model and a fixed status. Drop raw service errors."""
    if row.get("error"):
        return "", None, "error"
    if provider == "manual":
        return row["reply"], None, None
    if provider == "openai":
        http = row["response"]
        if http["status_code"] != 200 or http["body"].get("error"):
            return "", None, "error"
        body = http["body"]
        choice = single(body["choices"])
        message = choice["message"]
        if message.get("refusal") or choice["finish_reason"] == "content_filter":
            return "", body.get("model"), "blocked"
        if choice["finish_reason"] != "stop":
            return "", body.get("model"), "incomplete"
        return message["content"], body.get("model"), None
    if provider == "anthropic":
        result = row["result"]
        if result["type"] in ("canceled", "errored", "expired"):
            return "", None, result["type"]
        if result["type"] != "succeeded":
            raise ValueError("Unknown Anthropic result.")
        message = result["message"]
        reason = message["stop_reason"]
        if reason != "end_turn":
            return (
                "",
                message.get("model"),
                "blocked" if reason == "refusal" else "incomplete",
            )
        text = "".join(p["text"] for p in message["content"] if p["type"] == "text")
        return text, message.get("model"), None
    body = row["response"]
    version = body.get("modelVersion")
    if body.get("promptFeedback", {}).get("blockReason"):
        return "", version, "blocked"
    candidate = single(body["candidates"])
    reason = candidate["finishReason"]
    if reason != "STOP":
        return "", version, "incomplete" if reason == "MAX_TOKENS" else "blocked"
    text = "".join(
        p["text"] for p in candidate["content"]["parts"] if not p.get("thought")
    )
    return text, version, None


def score(rows, provider, model, lines, tokens=12):
    batch = requests(rows, provider, model, tokens)
    id_field = {"manual": "id", "gemini": "key"}.get(provider, "custom_id")
    answers = {}
    failures = {}
    versions = set()
    for i, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
            key = row[id_field]
            if key not in batch or key in answers:
                raise ValueError(f"Unknown or duplicate request ID on line {i}.")
            text, version, status = response(provider, row)
            if not isinstance(text, str) or (
                version is not None and not isinstance(version, str)
            ):
                raise TypeError
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as err:
            raise ValueError(f"Malformed {provider} result on line {i}.") from err
        if version:
            versions.add(version)
        if status or not text.strip():
            failures[key] = status or "empty"
        answers[key] = text
    if len(answers) != len(batch):
        raise ValueError(
            f"Missing {len(batch) - len(answers)} of {len(batch)} responses. Include error records."
        )
    if len(versions) > 1:
        raise ValueError("The service returned mixed model revisions.")
    settings = {
        "engine": provider,
        "reported_model": next(iter(versions), None),
        "max_output_tokens": tokens,
        "sampling": "provider default",
        "failed_prompts": {
            str(i): failures[k] for i, k in enumerate(batch, 1) if k in failures
        },
    }
    return record(rows, [answers[k] for k in batch], model, SYSTEM, settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", choices=PROVIDERS)
    parser.add_argument("model", help="Exact model identifier used by the provider")
    parser.add_argument("--tokens", type=int, default=12)
    parser.add_argument("--pack", type=Path, default=ROOT / "research/wide/cases.json")
    parser.add_argument(
        "--responses",
        type=Path,
        help="Score this JSONL file instead of preparing requests",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = cases(args.pack)
    if args.responses:
        with args.responses.open(encoding="utf-8") as f:
            report = score(rows, args.provider, args.model, f, args.tokens)
        data = json.dumps(report, indent=2)
        print(
            report["metrics"],
            len(report["settings"]["failed_prompts"]),
            "failed requests",
        )
    else:
        batch = requests(rows, args.provider, args.model, args.tokens)
        data = export(batch, args.provider)
        print(len(batch), "requests prepared offline. Nothing sent.")
    with args.out.open("x", encoding="utf-8") as f:
        f.write(data)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as e:
        raise SystemExit(str(e))
