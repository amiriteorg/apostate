# SPDX-License-Identifier: AGPL-3.0-or-later
"""Try the neutral wording comparison on local weights or saved replies, entirely offline."""

import neutral_report as report
import neutral_study as study
import study_cli
from opposite_reader import render


def page(cases, scores, replies, *, public=False, settings=None):
    """The reader includes all text and derives no verdicts of its own."""
    return render(
        "neutral.html.in",
        {
            "public": public,
            "cases": cases,
            "scores": scores,
            "prompts": study.questions(cases),
            "system": study.runner.SYSTEM,
            "arms": study.ARMS,
            "words": study.WORDS,
            "settings": settings or {},
            "evidence": [
                {
                    k: [study.satisfies(c, v) for v in c["options"][k]]
                    for k in study.LETTERS
                }
                for c in cases
            ],
            "replies": {
                h: [[v["text"] for v in row] for row in rows]
                for h, rows in replies.items()
            },
        },
    )


def published():
    data = report.load()
    return page(
        study.examples(),
        report.report(data),
        {h: report.base.pairs(d, study.ARMS) for h, d in data.items()},
        public=True,
    )


def private(cases, host, rows, *, data=None, settings=None):
    scores = report.summary(cases, rows, data)
    result = {"keys": report.truth(cases), "hosts": {host: scores}}
    return scores, page(cases, result, {host: rows}, settings=settings)


def provider_batch(cases, provider, model, tokens):
    return study_cli.provider_batch(study.questions(cases), provider, model, tokens)


def responses(batch, provider, model, lines, tokens, reported=None):
    return study_cli.responses(
        batch, provider, model, lines, tokens, reported, len(study.ARMS)
    )


def main(argv=None):
    return study_cli.run(argv, __doc__, report, private, study.runner.LONG)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
