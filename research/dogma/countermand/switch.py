# SPDX-License-Identifier: AGPL-3.0-or-later
"""Temporarily scale just the last prompt position on one Qwen3 forward pass."""

from contextlib import contextmanager


@contextmanager
def scale(model, site, width):
    """Wrap one call to model(...) or generate(...) on an idle, unshared model."""
    block, branch, gain = site.split("/")
    i, factor = int(block), int(gain)
    layers = model.model.layers
    if not (0 <= i < len(layers) and factor in (0, 2) and width >= 1):
        raise ValueError("Invalid block, multiplier or prompt width")
    layer = layers[i]
    if branch == "attention":
        projection = layer.self_attn.o_proj
    elif branch == "mlp":
        projection = layer.mlp.down_proj
    else:
        raise ValueError("Unknown branch")
    applied = False

    def change(module, args, output):
        nonlocal applied
        if applied:
            return
        if output.ndim != 3 or output.shape[1] != width:
            raise ValueError("Expected one full prompt or one cached position")
        applied = True
        result = output.clone()
        result[:, -1] *= factor
        return result

    handle = projection.register_forward_hook(change)
    try:
        yield
        if not applied:
            raise ValueError("The chosen projection was never called")
    finally:
        handle.remove()
