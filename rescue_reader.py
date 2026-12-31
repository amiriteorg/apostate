"""Publish every changed citation and the original source losses without scripts."""

from html import escape

from protocol import ROOT
from research.rescue import verify


def published():
    page = (ROOT / "rescue.html.in").read_text()
    for name in ("results", "replay"):
        data = verify.load(name)
        s = data["summary"]["fresh"]
        changes = s["swap"]
        details = []
        for i in sorted(set(changes["gained"] + changes["lost"] + s["missed"])):
            status = (
                "Gained"
                if i in changes["gained"]
                else "Lost"
                if i in changes["lost"]
                else "Still missed"
            )
            r = data["runs"][i]
            q, source, gold, _ = data["labels"]["rows"][i]
            paper = data["labels"]["papers"][source]
            details.append(
                f'<details id="{name}-{i}"><summary>{status} · row {i} · paper {escape(paper)}</summary>'
                f"<p>Question {escape(q)}</p><p>Citations {', '.join(map(str, gold))}</p>"
                f"<p>Original fifth result {r['short'][4]}<br>Proposed fifth result {r['swap'][4]}</p></details>"
            )
        page = page.replace("##" + name + "##", "\n".join(details))
    return page
