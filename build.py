"""Bundle the reader and examples into one offline file."""

import json
from protocol import ROOT, cases, prompts

rows = cases()
runs = []
for name in ("qwen", "qwen-guided", "examples", "adjusted"):
    report = json.loads((ROOT / (name + ".json")).read_text())
    if report.pop("cases") != rows or report.pop("prompts") != prompts(rows):
        raise ValueError(f"{name} uses a different protocol")
    runs.append(report)

# Store three prompt templates instead of repeating every passage three times.
templates = prompts([("", "{facts}", "{claim}", "", "")])
data = json.dumps([rows, templates, runs], separators=(",", ":")).replace(
    "<", r"\u003c"
)
(ROOT / "index.html").write_text(
    (ROOT / "page.html.in").read_text().replace("##DATA##", data)
)
