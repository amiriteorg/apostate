# SPDX-License-Identifier: AGPL-3.0-or-later
"""Load an Apostate preference as a removable rank-one Heretic modifier."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
from heretic.modifier import Modifier
from pydantic import BaseModel, ConfigDict, Field

import checkpoints
import style


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    preference: Literal["bare", "cite"]
    guide: Path = style.HERE / "guide.json"
    file: Path
    sha256: str = Field(pattern="^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Parameters:
    strength: float

    def __post_init__(self):
        if type(self.strength) not in (int, float) or not 0 <= self.strength <= 1:
            raise ValueError("Choose a strength from zero to one.")

    def to_dict(self):
        return asdict(self)

    def to_presentation_dict(self):
        return {"strength": str(self.strength)}

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


class Preference(Modifier[Parameters]):
    settings: Settings

    def init(self, ctx):
        model = ctx.get_model()
        checkpoints.verify(Path(model.settings.model), style.PIN)
        opts = self.settings
        values = style.load(opts.file, opts.sha256, style.guide(opts.guide))
        self.pair = style.select(values, opts.preference)
        model.apply_lora(1)

    def suggest_parameters(self, ctx, trial):
        return Parameters(trial.suggest_float("strength", 0.0, 1.0))

    def modify_model(self, ctx, parameters):
        a, b = self.pair
        layer = ctx.get_model().get_layers()[style.LAYER].mlp.down_proj
        with torch.no_grad():
            layer.lora_A["default"].weight.copy_(a)
            layer.lora_B["default"].weight.copy_(b * parameters.strength)

    def reset_model(self, ctx):
        model = ctx.get_model()
        if not model.reset_model():
            model.apply_lora(1)
