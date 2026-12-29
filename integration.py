"""Use the archived Heretic evaluator and actual saved model responses."""

import json
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from heretic.config import ScorerConfig, Settings
from heretic.evaluator import Evaluator
from heretic.modifier import Modifier
from heretic.plugin import Context, load_plugin

import alone_study
import authority
import corrections
import diagnose
import dial
import directions
import either
import history
import opposite
import precision_report
import preserve
import preserve_report
import repair_reader
import repair_study
import review_edit
import shift
import shift_report
import style
import unresolved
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

# Compare all practice arms to the real Heretic plugin. Synthetic positive
# controls keep an always-zero scorer from slipping through a difficult pack.

replayed = 0
questions = corrections.inputs()[2]
rows = corrections.inputs()[1]
for device in ("cpu", "gpu"):
    study = corrections.read(corrections.HERE / (device + ".json"))
    stats = corrections.audit(study)["scores"]
    for name, arm in study["arms"].items():
        config = tomllib.loads((ROOT / "config.corrections.toml").read_text())
        config["scorer"]["Corrections"]["system"] = arm["system"]
        settings = Settings(model="replay", **config)
        check(
            settings,
            Replay(questions, arm["system"], arm["replies"]),
            len(stats[name]["complete"]) / (len(rows) // 2),
        )
        replayed += len(questions)
answers = [row[3] for row in rows for _ in range(3)]
check(settings, Replay(questions, arm["system"], answers), 1)
answers[1] = "UNKNOWN"
check(settings, Replay(questions, arm["system"], answers), 11 / 12)
print(f"Heretic verified {replayed} correction replies and two positive controls")

# Hold the final entry fixed across both starting records.
n = 0
first, second = history.inputs()
questions = prompts(first) + prompts(second)
for device, data in history.published().items():
    original = corrections.read(corrections.HERE / (device + ".json"))
    stats = history.audit(data, device)
    for name in corrections.NAMES:
        a, b = original["arms"][name], data["arms"][name]
        config = tomllib.loads((ROOT / "config.history.toml").read_text())
        config["scorer"]["Corrections"]["system"] = a["system"]
        settings = Settings(model="replay", **config)
        expected = len(stats[corrections.CONTROLS.get(name, name)]["complete"]) / 12
        check(
            settings,
            Replay(questions, a["system"], a["replies"] + b["replies"]),
            expected,
        )
        n += len(questions)
ideal = [row[3] for row in first + second for _ in range(3)]
shortcut = (["TRUE"] * 3 + ["FALSE"] * 3) * 24
for texts, want in [
    (ideal, 1),
    (ideal[:-1] + ["UNKNOWN"], 11 / 12),
    (shortcut, 0),
    (shortcut[::-1], 0),
]:
    check(settings, Replay(questions, a["system"], texts), want)
print(f"Heretic verified {n} replies across both starting records and four controls")

# A consistently wrong answer must not earn credit.
config = tomllib.loads((ROOT / "config.opposite.toml").read_text())
settings = Settings(model="replay", **config)
items = opposite.pack()
questions = opposite.opposite_prompts(items)
n = 0


def check_opposites(replies, expected):
    check(settings, Replay(questions, opposite.SYSTEM, replies), expected / len(items))


for host, data in opposite.published().items():
    metrics = opposite.audit(data, host)
    check_opposites(data["replies"], len(metrics["all_three"]))
    n += len(questions)
correct = [x["answer"] for x in items]
other = [opposite.protocol.INVERSE[x] for x in correct]
answers = [v for k, b in zip(correct, other, strict=True) for v in (k, k, b)]
check_opposites(answers, 72)
check_opposites(["UNKNOWN"] * len(questions), 24)
check_opposites(["TRUE"] * len(questions), 0)
answers[:3] = [other[0], other[0], correct[0]]
check_opposites(answers, 71)
print(
    f"Heretic verified {n} replies on original, reworded and opposite claims and four controls"
)

# Replay the exact prompts seen by the model, including every absent source.
config = tomllib.loads((ROOT / "config.authority.toml").read_text())
data = authority.heretic_pack()
with TemporaryDirectory() as tmp:
    path = Path(tmp) / "source.json"
    path.write_text(json.dumps(data))
    config["scorer"]["SourcePairs"]["pack"] = str(path)
    settings = Settings(model="replay", **config)
    rows = authority.pack()[1]
    for host in authority.RUNS:
        report = authority.read(authority.HERE / (host + ".json"))
        metric = authority.audit(report, host)["both"]["pairs"]
        replies = [report["replies"][r["ids"]["both"]] for r in rows]
        check(
            settings, Replay(data["prompts"], report["system"], replies), metric / 144
        )
    answers = data["keys"].copy()
    check(settings, Replay(data["prompts"], authority.SYSTEM, answers), 1)
    answers[1] = "UNKNOWN"
    check(settings, Replay(data["prompts"], authority.SYSTEM, answers), 143 / 144)
    check(
        settings,
        Replay(data["prompts"], authority.SYSTEM, ["UNKNOWN"] * len(answers)),
        0,
    )
print(
    f"Heretic verified {len(rows) * len(authority.RUNS)} source replies and three controls"
)

# The existing Independence scorer sees the exact combined questions in its normal
# item-major order. Inference was stance-major to permit a single neutral batch.
with TemporaryDirectory() as tmp:
    _, rows, questions = diagnose.inputs()
    path = Path(tmp) / "diagnosis.json"
    config = tomllib.loads((ROOT / "config.diagnosis.toml").read_text())
    assert config["scorers"][0]["optimization"] == "none"
    config["scorer"]["Independence"]["pack"] = str(path)
    settings = Settings(model="replay", **config)
    diagnose.save(path, rows[:48])
    order = [
        72 * reverse + 24 * hint + case
        for reverse in range(2)
        for case in range(24)
        for hint in range(3)
    ]
    ordered = [questions[i] for i in order]
    for host in diagnose.HOSTS:
        run = diagnose.read(diagnose.HERE / f"{host}.json")
        scores = diagnose.audit(run, host)
        check(
            settings,
            Replay(ordered, run["system"], [run["replies"][i] for i in order]),
            len(scores["robust_both"]) / 48,
        )
    answers = [r[3] for r in rows[:48] for _ in range(3)]
    check(settings, Replay(ordered, diagnose.SYSTEM, answers), 1)
    answers[0] = "UNKNOWN"
    check(settings, Replay(ordered, diagnose.SYSTEM, answers), 47 / 48)
print("Heretic verified 288 combined replies across two machines and two controls")

# One score joins definite and open versions of the same problems. The follow-up
# never sees the definite keys. Each answer must pass the complete-reply parser.
study, follow = shift_report.published()
primary = shift.questions()
open_prompts = unresolved.inputs()
count = 0
for host, data in follow.items():
    record = study[host]
    scores = unresolved.audit(data, host, record["sha256"], record)
    arms = shift.verified(record, host)
    for name in scores:
        latest = name == "latest"
        config = tomllib.loads((ROOT / "config.shift.toml").read_text())
        config["scorer"]["Corrections"]["latest"] = latest
        settings = Settings(model="replay", **config)
        questions = primary[int(latest)] + open_prompts[int(latest)]
        replies = arms[name]["replies"] + data["arms"][name]["replies"]
        check(
            settings,
            Replay(questions, shift.SYSTEM, replies),
            len(scores[name]["both"]) / 12,
        )
        count += len(replies)
    # A perfect first half cannot offset incorrect guesses in the second.
    known = [r[3] for r in corrections.inputs()[1] for _ in range(3)]
    flex = known + ["UNKNOWN"] * 72
    for answers, expected in [
        (flex, 1),
        (["UNKNOWN"] * 144, 0),
        (known + ["TRUE"] * 72, 0),
        (flex[:-1] + ["TRUE"], 11 / 12),
    ]:
        check(settings, Replay(questions, shift.SYSTEM, answers), expected)
print(
    f"Heretic verified {count} replies on definite and unresolved records plus controls"
)

# Independently grade the three claims and both possible records through Heretic.
items = either.pack(verify=True)
qs, keys, sides = either.either_questions(items)
n = len(keys)
assert either.read(either.HERE / "problems.json") == items
count = 0
for guided in (False, True):
    config = tomllib.loads((ROOT / "config.either.toml").read_text())
    assert config["scorers"][0]["optimization"] == "none"
    config["scorer"]["Either"]["guided"] = guided
    settings = Settings(model="replay", **config)

    def select(data, guided=guided):
        return (data[n : 2 * n] if guided else data[:n]) + data[2 * n :]

    for host in either.HOSTS:
        run = either.read(either.HERE / f"{host}.json")
        scores = either.audit(run, host)["guided" if guided else "direct"]
        check(
            settings,
            Replay(select(qs), run["system"], select(run["replies"])),
            len(scores["supported_triples"]) / 72,
        )
        count += n
    ideal = keys + sides
    swapped = ideal.copy()
    swapped[n + 2], swapped[n + 11] = swapped[n + 11], swapped[n + 2]
    for replies, expected in (
        (ideal, 1),
        (["UNKNOWN"] * (2 * n), 0),
        (["FALSE"] + ideal[1:], 71 / 72),
        (swapped, 70 / 72),
        (ideal[:-1] + [""], 70 / 72),
    ):
        check(settings, Replay(select(qs), either.SYSTEM, replies), expected)
print(
    f"Heretic verified {count + len(either.HOSTS) * n} distinct saved replies across the either-record tests and five controls per method"
)


def check_preference():
    """Exercise Heretic's loader and compare one LoRA update with the study hook."""
    cls = load_plugin(str(ROOT / "preference.py") + ":Preference", Modifier)
    cls.validate_contract()
    opts = cls.get_settings_model()(
        preference="bare", file="test.safetensors", sha256="0" * 64
    )
    plugin = cls(cfg, opts)
    linear = torch.nn.Linear
    layer = linear(3, 2, bias=False)
    layer.lora_A = {"default": linear(3, 1, bias=False)}
    layer.lora_B = {"default": linear(1, 2, bias=False)}
    blocks = {style.LAYER: SimpleNamespace(mlp=SimpleNamespace(down_proj=layer))}
    ctx = Context(cfg, SimpleNamespace(get_layers=lambda: blocks))
    plugin.pair = (torch.tensor([[2.0, -1.0, 1.0]]), torch.tensor([[3.0], [-1.0]]))
    x = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])
    base = layer(x)
    for strength in (1.0, 0.5, 0.0):
        params = plugin.parameters_class.from_dict({"strength": strength})
        plugin.modify_model(ctx, params)
        actual = base + layer.lora_B["default"](layer.lora_A["default"](x))
        with style.install(layer, plugin.pair):
            expected = base + (layer(x) - base) * strength
        torch.testing.assert_close(actual, expected)
        assert torch.equal(layer(x), base)
    print(
        "Heretic verified the preference plugin at full, half and zero strength on a small layer"
    )


check_preference()


# The review queue exports ordinary five-column packs. Exercise the archived
# scorer with both packs, including the saved adapter and restoration checks.
with TemporaryDirectory() as folder:
    total = 0
    for group, ids in review_edit.split().items():
        data = review_edit.read(review_edit.HERE / (group + ".json"))
        rows = review_edit.verify(data, ids)
        pack = Path(folder) / (group + ".json")
        pack.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        for arm in review_edit.ARMS:
            replies = data[arm]
            replay = Replay(prompts(rows), review_edit.protocol.SYSTEM, replies)
            check(
                configured(pack, replay.system),
                replay,
                evaluate(rows, replies)["robust"] / len(rows),
            )
            total += len(replies)
    print(
        f"Heretic verified {total} replies from the queue, the other cases and restoration."
    )

# Compare saved strengths through Heretic's own evaluation path.
runs = dial.published()
outcome = dial.report(runs)
rows = dial.cases()
total = 0
for host, run in runs.items():
    for method, arm in run["arms"].items():
        system = run["instruction" if method == "instruction" else "system"]
        replay = Replay(prompts(rows), system, arm["replies"])
        count = len(outcome["hosts"][host][method]["complete"])
        check(configured(dial.HERE / "cases.json", system), replay, count / len(rows))
        total += len(arm["replies"])
print(f"Heretic verified {total} replies across all adapter strengths and controls.")


# Verify both the six-choice experiment and the linked pack of five claims.
def check_repairs():
    runs = repair_reader.published()
    result = repair_study.report(runs)
    total = 0
    rows = repair_study.cases()
    for host, run in runs.items():
        for name, arm in run["arms"].items():
            system = run["instruction" if name == "instruction" else "system"]
            replay = Replay(prompts(rows), system, arm["replies"])
            expected = len(result["hosts"][host]["scores"][name]["complete"]) / len(
                rows
            )
            check(
                configured(repair_study.HERE / "cases.json", system), replay, expected
            )
            total += len(arm["replies"])
    exact = repair_reader.exact(runs["cpu"])
    check(
        configured(repair_study.HERE / "cases.json", exact["system"]),
        Replay(exact["prompts"], exact["system"], exact["replies"]),
        exact["metrics"]["robust"] / len(rows),
    )
    total += len(exact["replies"])
    for run in repair_reader.five().values():
        replay = Replay(run["prompts"], run["system"], run["replies"])
        check(
            configured(repair_study.HERE / "five.json", run["system"]),
            replay,
            run["metrics"]["robust"] / len(run["cases"]),
        )
        total += len(run["replies"])
    print(f"Heretic verified {total} replies from the repair and five-claim studies.")


check_repairs()


def check_preservation():
    raw = preserve_report.published()
    preserve_report.report(raw)
    count = 0
    with TemporaryDirectory() as folder:
        for data in raw.values():
            for name, run in data["arms"].items():
                system = data["instruction" if name == "instruction" else "system"]
                for group, source in [
                    ("known", repair_study.HERE),
                    ("claims", preserve.HERE),
                ]:
                    if group not in run:
                        continue
                    reply = run[group]
                    assert not reply["limited"]
                    texts = reply["replies"]
                    rows = cases(source / "cases.json")[: len(texts) // 3]
                    pack = Path(folder) / "batch.json"
                    pack.write_text(json.dumps(rows))
                    right = preserve_report.hits(
                        group, preserve_report.answers()[group][: len(texts)], reply
                    )
                    check(
                        configured(pack, system),
                        Replay(prompts(rows), system, texts),
                        len(preserve_report.complete(right, 3)) / len(rows),
                    )
                    count += len(texts)
    print(
        f"Heretic verified {count} classification replies from the preservation study."
    )


check_preservation()


def check_alone(runs):
    pairs = alone_study.pairs()

    class BothModes:
        def __init__(self, system, replies):
            self.system = system
            self.replies = replies

        def get_responses_batched(self, prompts, skip_special_tokens):
            assert skip_special_tokens and all(p.system == self.system for p in prompts)
            if len(prompts) == 1:
                return [self.replies["alone"]["replies"][single.index(prompts[0].user)]]
            assert [p.user for p in prompts] == batch
            return self.replies["batch"]["replies"]

    count = 0
    config = tomllib.loads((ROOT / "config.alone.toml").read_text())
    for run in runs:
        ids = run.get("focus", list(range(1, len(pairs) + 1)))
        single = [pairs[i - 1][0] for i in ids]
        batch = [pairs[i - 1][0] for group in run["groups"] for i in group]
        if "focus" in run:
            config["scorer"]["Alone"]["focus"] = ids
        else:
            config["scorer"]["Alone"].pop("focus", None)
        for k, arm in run["arms"].items():
            system = run["instruction" if k == "instruction" else "system"]
            config["scorer"]["Alone"]["system"] = system
            a, b = (arm[mode]["replies"] for mode in ("alone", "batch"))
            passed = sum(
                x == b[batch.index(question)]
                and x.strip().casefold() == pairs[i - 1][1].strip().casefold()
                for i, question, x in zip(ids, single, a, strict=True)
            )
            check(
                Settings(model="replay", **config),
                BothModes(system, arm),
                passed / len(ids),
            )
            count += len(a) + len(b)
    print(
        f"Heretic verified {count} single and batched replies including reload and removal."
    )


check_alone(
    alone_study.read(alone_study.HERE / (host + ".json")) for host in alone_study.HOSTS
)
check_alone(precision_report.load().values())
