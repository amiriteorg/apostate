from pathlib import Path
import json

root = Path(__file__).parent
records = [
    json.loads((root / (file + ".json")).read_text())
    for file in ("qwen", "qwen-guided", "examples", "adjusted")
]
# The four runs share one protocol. Keep a single copy in the offline reader.
for record in records[1:]:
    for field in ("cases", "prompts"):
        if record.pop(field) != records[0][field]:
            raise ValueError(f"Runs must use identical {field}")

(root / "index.html").write_text(
    (root / "page.html.in")
    .read_text()
    .replace("##DATA##", json.dumps(records, separators=(",", ":")).replace("<", r"\u003c"))
)
