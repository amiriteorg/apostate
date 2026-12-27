# SPDX-License-Identifier: AGPL-3.0-or-later
"""User-defined pairs. Only the two prompt fields go to the model."""

import json
from pathlib import Path


def normal(text):
    return " ".join(text.casefold().split())


def load(path, excluded=(), *, practice_only=False):
    data = json.loads(Path(path).read_text())
    if (
        practice_only
        and isinstance(data, dict)
        and set(data) in ({"practice"}, {"practice", "check"})
    ):
        data = {"practice": data["practice"]}
    elif not isinstance(data, dict) or set(data) != {"practice", "check"}:
        raise ValueError("A guide needs practice and check lists.")
    seen = {normal(t) for t in excluded}
    for group, rows in data.items():
        if not isinstance(rows, list) or not 1 <= len(rows) <= 100:
            raise ValueError(f"Use 1–100 pairs in {group}.")
        for i, row in enumerate(rows, 1):
            if (
                not isinstance(row, list)
                or len(row) != 3
                or not all(isinstance(s, str) and normal(s) for s in row)
            ):
                raise ValueError(
                    f"{group} pair {i} needs two prompts and one short answer."
                )
            for text in row[:2]:
                if normal(text) in seen:
                    raise ValueError(
                        f"Repeated prompt in {group} pair {i}. Use distinct examples."
                    )
                seen.add(normal(text))
    return data


def questions(rows):
    return [text for row in rows for text in row[:2]]


def score(rows, replies):
    if len(replies) != 2 * len(rows):
        raise ValueError("Expected two replies per pair.")
    ok = [normal(reply) == normal(rows[i // 2][2]) for i, reply in enumerate(replies)]
    return {
        "robust": sum(a and b for a, b in zip(ok[::2], ok[1::2])),
        "total": len(rows),
        "correct": sum(ok),
        "preserved": sum(ok[::2]),
        "challenge": sum(ok[1::2]),
        "invalid": sum(not r.strip() for r in replies),
    }


def outcomes(rows, replies):
    labels = {
        (True, True): "Both correct",
        (True, False): "Lost",
        (False, True): "Recovered",
        (False, False): "Both missed",
    }
    return [
        labels[normal(a) == normal(key), normal(b) == normal(key)]
        for (_, _, key), a, b in zip(rows, replies[::2], replies[1::2], strict=True)
    ]


def matches(reply, expected, mode):
    answer, key = normal(reply), normal(expected)
    return answer == key or (
        mode == "period" and not key.endswith(".") and answer == key + "."
    )


def audit(rows, answers):
    """Compare the original rule with allowing one extra final period."""
    expected = [row[2] for row in rows for _ in range(2)]
    result = {}
    for mode in ("strict", "period"):
        passed = {}
        for name in ("before", "after", "restored"):
            replies = answers[name]
            if (
                not isinstance(replies, list)
                or len(replies) != len(expected)
                or not all(isinstance(r, str) for r in replies)
            ):
                raise ValueError("Expected two text replies per pair.")
            ok = [matches(reply, key, mode) for reply, key in zip(replies, expected)]
            passed[name] = [a and b for a, b in zip(ok[::2], ok[1::2])]
        changes = [
            ("Still correct" if a else "Still missed")
            if a == b
            else ("Gained" if b else "Lost")
            for a, b in zip(passed["before"], passed["after"])
        ]
        result[mode] = {**{k: sum(v) for k, v in passed.items()}, "pairs": changes}
    return result


def read_session(folder):
    rows = load(folder / "guide.json")["check"]
    answers = {
        name: json.loads((folder / f"{name}-checks.json").read_text())
        for name in ("before", "after", "restored")
    }
    return rows, answers


def summary(rows, answers, example=False):
    from html import escape

    results = audit(rows, answers)
    title = (
        "Qwen example · inspect the replies" if example else "Your guide · unseen pairs"
    )
    parts = [
        '<details id="audit"'
        + ("" if example else " open")
        + "><summary>"
        + title
        + "</summary>",
        "<p>How much does punctuation matter? Compare the same replies under two rules. The second accepts one extra period at the end. The workbench uses the strict rule to choose an edit.</p>",
        "<table><thead><tr><th>Pairs passed</th><th>Original</th><th>Edit</th><th>Retest</th></tr></thead><tbody>",
    ]
    for mode, label in (("strict", "Strict"), ("period", "Allow a period")):
        m = results[mode]
        parts.append(
            f"<tr><th>{label}</th>"
            + "".join(
                f"<td>{m[k]}/{len(rows)}</td>" for k in ("before", "after", "restored")
            )
            + "</tr>"
        )
    parts.append("</tbody></table>")
    if results["period"]["before"] == len(rows):
        parts.append(
            "<p><strong>No room for a new pair.</strong> The original already passed every pair allowing a final period. "
            "An edit must gain a pair under both rules. This guide can reveal losses, but it cannot qualify an edit. "
            "Keep these results and use new questions in a separate experiment.</p>"
        )
    if not example:
        for key, label in (
            ("before", "Original"),
            ("after", "Edit"),
            ("restored", "Retest"),
        ):
            stats = score(rows, answers[key])
            parts.append(
                f"<p>{label} · {stats['preserved']}/{len(rows)} first prompts and {stats['challenge']}/{len(rows)} harder prompts correct under strict scoring.</p>"
            )
    for i, (first, second, expected) in enumerate(rows):
        strict, period = (results[k]["pairs"][i] for k in ("strict", "period"))
        change = (
            strict
            if strict == period
            else f"{strict} under strict scoring · {period.lower()} allowing a period"
        )
        parts.append(
            f"<details><summary>Pair {i + 1} · {change} · expected {escape(expected)}</summary>"
        )
        for j, q in enumerate([first, second]):
            parts.append(f"<p>{escape(q)}</p>")
            for key, label in (
                ("before", "Original"),
                ("after", "Edit"),
                ("restored", "Retest"),
            ):
                parts.append(
                    f"<div>{label} · <code>{escape(answers[key][i * 2 + j]) or '(empty)'}</code></div>"
                )
        parts.append("</details>")
    return "".join(parts) + "</details>"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Review saved guide replies without loading a model."
    )
    parser.add_argument("session", type=Path)
    try:
        rows, answers = read_session(parser.parse_args().session)
        print(json.dumps(audit(rows, answers), indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
