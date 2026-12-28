"""Use the archived Heretic evaluator and actual saved model responses."""

import json
import tomllib

from heretic.config import ScorerConfig, Settings
from heretic.evaluator import Evaluator

import directions
from choices import FILES, HERE, results, sections
from protocol import ROOT, cases, evaluate, prompts


class Replay:
    def __init__(self, questions, system, replies):
        assert len(questions) == len(replies)
        self.questions, self.system, self.replies = questions, system, replies

    def get_responses_batched(self, questions, skip_special_tokens):
        assert [p.user for p in questions] == self.questions
        assert all(p.system == self.system for p in questions)
        return self.replies


def check(settings, replay, expected):
    evaluator = Evaluator(settings, replay)
    assert evaluator.baseline_scores[0][1].value == expected
    assert evaluator.get_scores()[0][1].value == expected


cfg = Settings(
    model="replay", **tomllib.loads((ROOT / "config.apostate.toml").read_text())
)
assert cfg.scorers[-1].optimization == "maximize"


def configured(pack, system):
    return Settings(
        model="replay",
        scorers=cfg.scorers[-1:],
        scorer={"Independence": {"pack": str(pack), "system": system}},
    )


default = Settings.model_construct(
    scorers=[
        ScorerConfig(
            plugin=str(ROOT / "independence.py") + ":Independence",
            optimization="maximize",
        )
    ]
)
for name in ["qwen", "qwen-guided", "examples", "adjusted"]:
    report = json.loads((ROOT / (name + ".json")).read_text())
    replay = Replay(report["prompts"][:18], report["system"], report["replies"][:18])
    settings = (
        default if name == "qwen" else configured("development.json", replay.system)
    )
    check(settings, replay, evaluate(cases()[:6], replay.replies)["robust"] / 6)
print("Heretic replay passed")

# Check the published whole replies through Heretic's plugin API. The first
# line and token scores are diagnostics and must never affect its objective.
count = 0
for key in ("qwen4-mlx", "q4", "q8"):
    study = json.loads((HERE / f"{key}.json").read_text())
    scores = results(study)
    for pack, start, rows in sections(study["packs"]):
        if pack == "previous":
            continue
        for name, run in study["arms"].items():
            replies = run["replies"][start : start + 3 * len(rows)]
            check(
                configured(FILES[pack], run["system"]),
                Replay(prompts(rows), run["system"], replies),
                scores[pack][name]["whole"]["cases"] / len(rows),
            )
            count += len(replies)
print(f"Heretic verified the whole-reply case scores for {count} saved replies")

count = 0
pack = directions.HERE / "cases.json"
rows = cases(pack)
for study in directions.published():
    scores = directions.audit(study)["scores"]
    for name, run in study["arms"].items():
        # Audit checks the control records against their paired runs first.
        pair = {"zero": "original", "restored": "original", "reloaded": "split"}
        expected = scores[pair.get(name, name)]["whole"]["cases"]
        replay = Replay(prompts(rows), run["system"], run["replies"])
        check(configured(pack, run["system"]), replay, expected / len(rows))
        count += len(replay.replies)
print(f"Heretic verified the new case scores for {count} classification replies")
