# SPDX-License-Identifier: AGPL-3.0-or-later
"""Secondary analysis fixed after tuning, before seeing test scores.

The selected model accepted 31 wrong questions on tuning versus 22 for
the tuned control. Raise the decision threshold until neither kind of
false support exceeds that control on tuning. Predict fewer wrong
question accepts on test than Witness at zero, while still solving more
records than tuned Qwen. Leave the primary model and decision untouched.
"""

import argparse
import json
from pathlib import Path

from metrics import count, decisions


def choose(margins, control):
    for cut in sorted({0.0, *(v for v in margins if v > 0)}):
        stats = count(decisions(margins, cut))
        if all(stats[k] <= control[k] for k in ("wrong_question", "wrong_answer")):
            return {"cut": cut, "tune": stats}
    raise ValueError("Invalid error limits")


def calibrate(folder, fit_dir):
    from safetensors.torch import load_file

    from fit import margins, read

    settings = json.loads((fit_dir / "tuning.json").read_bytes())
    data = margins(
        read(folder, "tune")[0], load_file(fit_dir / "head.safetensors")["score.weight"]
    )
    return {"margins": data, **choose(data, settings["tuned"])}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "fit", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    result = calibrate(a.features, a.fit)
    with a.out.open("x") as f:
        print(json.dumps(result, indent=2), file=f)
    print(result["cut"], result["tune"])
