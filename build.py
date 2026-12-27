from pathlib import Path
import json

root = Path(__file__).parent
records = [
    json.loads((root / (file + ".json")).read_text())
    for file in ("qwen", "qwen-guided", "examples", "adjusted")
]
(root / "index.html").write_text(
    (root / "page.html.in")
    .read_text()
    .replace("##DATA##", json.dumps(records).replace("<", r"\u003c"))
)
