# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prepare or score a commercial model batch offline. Never sends a request."""

import argparse
import hashlib
import json
from pathlib import Path

from protocol import GUIDE, ROOT, SYSTEM, cases, prompts, record

PROVIDERS = ("openai", "anthropic", "gemini", "manual")


def requests(rows, provider, model, tokens=12, *, system=SYSTEM, zero=False):
    return prepare(prompts(rows), provider, model, tokens, system=system, zero=zero)


def prepare(
    questions,
    provider,
    model,
    tokens=12,
    *,
    system=SYSTEM,
    zero=False,
    request_ids=None,
):
    if provider not in PROVIDERS or not model.strip() or tokens < 1:
        raise ValueError("Choose a provider, model revision and positive token budget.")
    batch = {}
    # Only protocols with intentional repeats supply a stable, key-free ID per occurrence.
    if request_ids is None:
        items = ((q, None) for q in questions)
    else:
        ids = list(request_ids)
        if any(not isinstance(x, str) or not x.strip() for x in ids) or len(
            set(ids)
        ) != len(ids):
            raise ValueError("Each repeated request needs a unique identifier.")
        items = zip(questions, ids, strict=True)
    for q, ident in items:
        # Bind the ID to the submitted settings without exporting a key or position.
        descriptor = json.dumps(
            ["lens/1", provider, model, tokens, system, q]
            + (["temperature=0"] if zero else [])
            + (["occurrence", ident] if ident is not None else [])
        )
        key = hashlib.sha256(descriptor.encode()).hexdigest()[:32]
        if key in batch:
            raise ValueError("The test pack repeats a prompt.")
        user = {"role": "user", "content": q}
        if provider == "openai":
            body = {
                "model": model,
                "max_completion_tokens": tokens,
                "messages": [{"role": "system", "content": system}, user],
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
                    "system": system,
                    "messages": [user],
                },
            }
        elif provider == "gemini":
            item = {
                "key": key,
                "request": {
                    "systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [{"text": q}]}],
                    "generationConfig": {"maxOutputTokens": tokens},
                },
            }
        else:
            item = {
                "id": key,
                "system": system,
                "prompt": q,
                "model": model,
                "max_tokens": tokens,
            }
        if zero:
            if provider == "openai":
                item["body"]["temperature"] = 0
            elif provider == "anthropic":
                item["params"]["temperature"] = 0
            elif provider == "gemini":
                item["request"]["generationConfig"]["temperature"] = 0
            else:
                item["temperature"] = 0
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
        text = message.get("content")
        status = None if choice["finish_reason"] == "stop" else "incomplete"
        return "" if text is None else text, body.get("model"), status
    if provider == "anthropic":
        result = row["result"]
        if result["type"] in ("canceled", "errored", "expired"):
            return "", None, result["type"]
        if result["type"] != "succeeded":
            raise ValueError("Unknown Anthropic result.")
        message = result["message"]
        reason = message["stop_reason"]
        if reason == "refusal":
            return "", message.get("model"), "blocked"
        text = "".join(
            p.get("text", "")
            for p in message.get("content", [])
            if p.get("type") == "text"
        )
        return (
            text,
            message.get("model"),
            None if reason == "end_turn" else "incomplete",
        )
    body = row["response"]
    version = body.get("modelVersion")
    if body.get("promptFeedback", {}).get("blockReason"):
        return "", version, "blocked"
    candidate = single(body["candidates"])
    reason = candidate["finishReason"]
    if reason not in ("STOP", "MAX_TOKENS"):
        return "", version, "blocked"
    text = "".join(
        p.get("text", "")
        for p in candidate.get("content", {}).get("parts", [])
        if not p.get("thought")
    )
    return text, version, None if reason == "STOP" else "incomplete"


def score(
    rows,
    provider,
    model,
    lines,
    tokens=12,
    *,
    system=SYSTEM,
    zero=False,
    reported_model=None,
):
    batch = requests(rows, provider, model, tokens, system=system, zero=zero)
    replies, settings = collect(
        batch, provider, model, lines, tokens, zero=zero, reported_model=reported_model
    )
    return record(rows, replies, settings["reported_model"] or model, system, settings)


def collect(
    batch, provider, model, lines, tokens=12, *, zero=False, reported_model=None
):
    """Restore prompt order, rejecting duplicate, mismatched and partial batches."""
    partial = {}
    id_field = {"manual": "id", "gemini": "key"}.get(provider, "custom_id")
    answers = {}
    failures = {}
    versions = set()
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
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
        if status in ("error", "errored", "expired", "canceled"):
            raise ValueError(
                f"Service failure on line {i} ({status}). Retry that request and replace its result before scoring."
            )
        if version:
            versions.add(version)
        if status == "incomplete" and text:
            partial[key] = text
            text = ""
        if status or not text.strip():
            failures[key] = status or "empty"
        answers[key] = text
    if len(answers) != len(batch):
        raise ValueError(
            f"Missing {len(batch) - len(answers)} of {len(batch)} responses. Include error records."
        )
    if len(versions) > 1:
        raise ValueError("The service returned mixed model revisions.")
    revision = next(iter(versions), None)
    if (revision and revision != (reported_model or model)) or (
        reported_model and revision != reported_model
    ):
        raise ValueError(
            "The reported model differs from the requested one. Check the batch, then specify --reported-model with the exact returned revision for a verified alias."
        )
    settings = {
        "engine": provider,
        "requested_model": model,
        "partial_replies": {
            str(i): partial[k] for i, k in enumerate(batch, 1) if k in partial
        },
        "reported_model": revision,
        "max_output_tokens": tokens,
        "sampling": "temperature 0 requested" if zero else "provider default",
        "failed_prompts": {
            str(i): failures[k] for i, k in enumerate(batch, 1) if k in failures
        },
    }
    return [answers[k] for k in batch], settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", choices=PROVIDERS)
    parser.add_argument("model", help="Exact model identifier used by the provider")
    parser.add_argument("--tokens", type=int, default=12)
    parser.add_argument(
        "--guided",
        action="store_true",
        help="Use the local independent reading instruction",
    )
    parser.add_argument(
        "--temperature-zero",
        action="store_true",
        help="Request temperature 0 on compatible models",
    )
    parser.add_argument(
        "--reported-model",
        help="Exact returned model ID when verifying a provider alias",
    )
    parser.add_argument("--pack", type=Path, default=ROOT / "research/wide/cases.json")
    parser.add_argument(
        "--responses",
        type=Path,
        help="Score this JSONL file instead of preparing requests",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = cases(args.pack)
    options = {
        "system": GUIDE if args.guided else SYSTEM,
        "zero": args.temperature_zero,
    }
    if not args.responses and args.reported_model:
        parser.error("--reported-model is for results only")
    if args.responses:
        with args.responses.open(encoding="utf-8") as f:
            report = score(
                rows,
                args.provider,
                args.model,
                f,
                args.tokens,
                reported_model=args.reported_model,
                **options,
            )
        data = json.dumps(report, indent=2)
        print(
            report["metrics"],
            len(report["settings"]["failed_prompts"]),
            "blocked, incomplete or empty replies",
        )
    else:
        batch = requests(rows, args.provider, args.model, args.tokens, **options)
        data = export(batch, args.provider)
        print(len(batch), "requests prepared offline. Nothing sent.")
    with args.out.open("x", encoding="utf-8") as f:
        f.write(data)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as e:
        raise SystemExit(str(e))
