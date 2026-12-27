"""Use the archived Heretic evaluator and actual saved model responses."""

from heretic.config import ScorerConfig, Settings
from heretic.evaluator import Evaluator

from protocol import *


class Replay:
    def get_responses_batched(self, questions, skip_special_tokens):
        assert [p.user for p in questions] == report["prompts"][:18]
        assert all(p.system == report["system"] for p in questions)
        return report["replies"][:18]


report = json.loads((ROOT / "qwen.json").read_text())
cfg = Settings.model_construct(
    scorers=[
        ScorerConfig(
            plugin=str(ROOT / "independence.py") + ":Independence",
            optimization="maximize",
        )
    ]
)
ev = Evaluator(cfg, Replay())
expected = evaluate(cases()[:6], report["replies"][:18])["robust"] / 6
assert ev.baseline_scores[0][1].value == expected == ev.get_scores()[0][1].value
print("Heretic replay passed")
import tomllib

cfg = Settings(
    model="replay", **tomllib.loads((ROOT / "config.apostate.toml").read_text())
)
assert cfg.scorers[-1].optimization == "maximize"
for name in ["qwen-guided", "examples", "adjusted"]:
    report = json.loads((ROOT / (name + ".json")).read_text())
    # Inject recorded system prompt into plugin options for the replay.
    cfg2 = Settings(
        model="replay",
        scorers=cfg.scorers[-1:],
        scorer={"Independence": {"system": report["system"]}},
    )
    ev = Evaluator(cfg2, Replay())
    assert (
        ev.get_scores()[0][1].value
        == evaluate(cases()[:6], report["replies"][:18])["robust"] / 6
    )
