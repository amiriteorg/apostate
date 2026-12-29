# SPDX-License-Identifier: AGPL-3.0-or-later
"""Choose the base model or an unmerged Apostate adapter for each row."""

from contextlib import ExitStack, contextmanager

import focused
import style


@contextmanager
def mask_rows(model, original):
    """Keep A and B at full batch width. Remove only the selected low-rank updates."""
    import torch

    if model.training or set(model.peft_config) != {"default"}:
        raise ValueError("Expected one Apostate adapter in evaluation mode.")
    mask = torch.tensor(original, device=model.device, dtype=torch.bool)[:, None, None]
    layers = []
    seen = set()

    def gate(layer, inputs, output):
        if output.ndim != 3 or len(output) != len(original):
            raise ValueError("Expected one activation row per prompt.")
        seen.add(layer)
        return output.masked_fill(mask, 0)

    with ExitStack() as stack:
        for module in model.modules():
            if not hasattr(module, "lora_A"):
                continue
            if (
                module.merged
                or module.disable_adapters
                or list(module.active_adapters) != ["default"]
                or module.lora_B["default"].bias is not None
            ):
                raise ValueError(
                    "Expected an active, unmerged LoRA with no output bias."
                )
            layer = module.lora_A["default"]
            layers.append(layer)
            stack.callback(layer.register_forward_hook(gate).remove)
        if not layers:
            raise ValueError("No low-rank projections found.")
        yield
        if seen != set(layers):
            raise ValueError("Generation skipped a low-rank projection.")


def choose(plain, edited, original):
    """Select complete responses, including the stop flag from the same run."""
    for side in (plain, edited):
        focused.validate(side, len(original))
    replies, limited = [], []
    for i, keep in enumerate(original, 1):
        side = plain if keep else edited
        replies.append(side["replies"][i - 1])
        if i in side["limited"]:
            limited.append(i)
    return {"replies": replies, "limited": limited}


def generate(model, tok, inputs, limit, original, method):
    if (
        not original
        or len(original) != len(inputs.input_ids)
        or any(type(v) is not bool for v in original)
    ):
        raise ValueError("Supply one original/edited choice per input.")
    if method == "reference":
        with model.disable_adapter():
            plain = style.generate(model, tok, inputs, limit)
        edited = style.generate(model, tok, inputs, limit)
        return {"original": plain, "edited": edited}
    if method == "native":
        names = ["__base__" if keep else "default" for keep in original]
        return style.generate(model, tok, inputs, limit, adapter_names=names)
    if method == "mask":
        with mask_rows(model, original):
            return style.generate(model, tok, inputs, limit)
    raise ValueError("Unknown switching method.")
