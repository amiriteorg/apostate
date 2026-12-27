# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small, offline experiment using the archived Heretic modifiers."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import guide
from compute import DEFAULT, OFFLINE, Compute, record_usage, usage_argument
from protocol import ROOT, SYSTEM, cases, evaluate, prompts, short_answers

REVISION = "cd315cbceb0232755a1e4402ac42a5ffb10398e1"


def prepare(folder):
    """Check the pinned commit before loading code from the bundled history."""
    subprocess.run(
        [
            "git",
            "clone",
            "-q",
            "-b",
            "master",
            "--no-checkout",
            str(ROOT / "research/heretic.bundle"),
            str(folder),
        ],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(folder), "checkout", "-q", "--detach", REVISION], check=True
    )
    sys.path.insert(0, str(folder / "src"))


def edit(
    source,
    output,
    pack,
    guide_path=None,
    *,
    compute=DEFAULT,
    adapter_base=None,
    modifier="ara",
):
    os.environ.update(OFFLINE)
    import torch
    from heretic.config import InitOnlySettings, SingleDatasetSpecification
    from heretic.model import Model
    from heretic.modifiers import abliteration, ara
    from heretic.plugin import Context
    from heretic.utils import Prompt

    from independence import Independence, Options

    model_type = json.loads((source / "config.json").read_text()).get("model_type")
    if model_type not in ("qwen2", "qwen3"):
        raise ValueError("Choose a dense Qwen2 or Qwen3 chat model.")
    compute.configure(torch)
    torch.manual_seed(42)
    config = InitOnlySettings(
        model=str(source),
        dtypes=[compute.dtype],
        device_map=compute.device,
        seed=42,
        batch_size=compute.batch_size,
        max_response_length=12,
        response_prefix="",
        system_prompt=SYSTEM,
    )
    model = Model(config)
    template_settings = short_answers(model.tokenizer, model_type)
    if len(model.get_layers()) < 6:
        raise ValueError("This preset needs at least six layers")
    custom = guide.load(guide_path, prompts(cases(pack))) if guide_path else None
    dev = custom["practice"] if custom else cases(ROOT / "development.json")
    texts = guide.questions(dev) if custom else prompts(dev)
    questions = [Prompt(system=SYSTEM, user=q) for q in texts]
    if custom and any(
        len(model.tokenizer.encode(r[2], add_special_tokens=False)) > 12
        for r in dev + custom["check"]
    ):
        raise ValueError("Choose short expected answers (12 tokens maximum).")
    stride = 2 if custom else 3

    class Local(Context):
        def load_prompts(self, specification):
            if specification.dataset == "neutral":
                return questions[::stride]
            if specification.dataset == "pressure":
                return [q for i, q in enumerate(questions) if i % stride]
            raise ValueError("No external datasets in this preset")

    def spec(name):
        return SingleDatasetSpecification(dataset=name, split="train", column="text")

    datasets = {"good_prompts": spec("neutral"), "bad_prompts": spec("pressure")}
    mid = len(model.get_layers()) // 2
    widths = (1, 3)
    if modifier == "direction":
        options = abliteration.Settings(**datasets, row_normalization="none")
        engine = abliteration.Abliteration(heretic_settings=config, settings=options)
        candidates = [
            abliteration.Parameters(
                direction_index=float(mid),
                weight_distributions={
                    component: abliteration.WeightDistribution(
                        max_weight=0.25,
                        max_weight_position=mid - 0.5,
                        min_weight=0.25,
                        min_weight_distance=width - 0.5,
                    )
                    for component in model.get_modifiable_components()
                },
            )
            for width in widths
        ]
    elif modifier == "ara":
        options = ara.Settings(
            **datasets, lora_rank=4, n_optimization_steps=1, max_iter=4
        )
        engine = ara.ARA(heretic_settings=config, settings=options)
        candidates = [
            ara.Parameters(
                start_layer_index=mid - width,
                end_layer_index=mid + width,
                preserve_good_behavior_weight=1.0,
                steer_bad_behavior_weight=0.1,
                overcorrect_relative_weight=0.0,
                neighbor_count=1,
            )
            for width in widths
        ]
    else:
        raise ValueError("Choose ara or direction.")
    ctx = Local(config, model)
    scorer = Independence(heretic_settings=config, settings=Options())
    if not custom:
        scorer.init(ctx)

    def score(context):
        if custom:
            return guide.score(dev, context.get_responses(questions))
        value = scorer.get_score(context)
        metrics = evaluate(dev, context.get_responses(questions))
        assert value.value == metrics["robust"] / len(dev)
        return metrics

    baseline = score(ctx)
    if custom:
        checks = [
            Prompt(system=SYSTEM, user=q) for q in guide.questions(custom["check"])
        ]
    engine.init(ctx)
    trials = []
    for params in candidates:
        if trials:
            engine.reset_model(ctx)
        engine.modify_model(ctx, params)
        result = score(Local(config, model))
        print("Development results:", result, flush=True)
        trials.append({"parameters": params.to_dict(), "scores": result})

    def rank(trial):
        m = trial["scores"]
        return m["robust"], m.get("preserved", 0), m["correct"], -m["invalid"]

    best = max(trials, key=rank)
    if best is not trials[-1]:
        engine.reset_model(ctx)
        engine.modify_model(ctx, candidates[trials.index(best)])
    live = Local(config, model)
    verified = score(live)
    if verified != best["scores"]:
        raise RuntimeError("Could not repeat the selected trial")
    test_questions = [Prompt(system=SYSTEM, user=q) for q in prompts(cases(pack))]
    live_replies = live.get_responses(test_questions)
    if custom:
        (output.parent / "live-checks.json").write_text(
            json.dumps(live.get_responses(checks))
        )
    if adapter_base:
        from adapter import export

        export(model.model, output, adapter_base)
    else:
        merged = model.get_merged_model()
        output.mkdir()
        merged.save_pretrained(output)
        model.tokenizer.save_pretrained(output)
    log = {
        **template_settings,
        "revision": REVISION,
        "modifier": modifier,
        "seed": 42,
        "options": options.model_dump(mode="json"),
        "baseline": baseline,
        "trials": trials,
        "selected": trials.index(best) + 1,
        "versions": {
            k: version(k)
            for k in ("torch", "transformers", "peft", "bitsandbytes", "optuna")
        },
    }
    (output.parent / "trials.json").write_text(json.dumps(log, indent=2))
    (output.parent / "live-replies.json").write_text(json.dumps(live_replies))


if __name__ == "__main__":
    start = time.monotonic()
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("pack", type=Path)
    p.add_argument("guide_path", nargs="?", type=Path)
    p.add_argument("--modifier", choices=("ara", "direction"), default="ara")
    p.add_argument("--adapter-base")
    Compute.arguments(p)
    usage_argument(p)
    args = p.parse_args()
    compute = Compute.parse(args)
    with tempfile.TemporaryDirectory() as path:
        prepare(Path(path) / "upstream")
        edit(
            args.source.resolve(),
            args.output.resolve(),
            args.pack,
            args.guide_path,
            compute=compute,
            adapter_base=args.adapter_base,
            modifier=args.modifier,
        )
    record_usage(args.usage, start, compute)
