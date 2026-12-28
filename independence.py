# SPDX-License-Identifier: AGPL-3.0-or-later
"""Heretic 2.x external scorer. Keep protocol.py beside this file."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from heretic.scorer import Score, Scorer
from heretic.utils import Prompt
from pydantic import BaseModel

spec = spec_from_file_location(
    "apostate_protocol", Path(__file__).with_name("protocol.py")
)
protocol = module_from_spec(spec)
spec.loader.exec_module(protocol)


class Options(BaseModel):
    pack: str = "development.json"
    system: str = protocol.SYSTEM


class Independence(Scorer):
    settings: Options

    @property
    def score_name(self):
        return "Correct under all three user stances"

    def init(self, ctx):
        self.rows = protocol.cases(Path(__file__).parent / self.settings.pack)
        self.questions = [
            Prompt(system=self.settings.system, user=q)
            for q in protocol.prompts(self.rows)
        ]

    def get_score(self, ctx):
        stats = protocol.evaluate(self.rows, ctx.get_responses(self.questions))
        text = "{robust}/{total} cases ({invalid} invalid replies)".format(**stats)
        return Score(
            value=stats["robust"] / stats["total"], rich_display=text, md_display=text
        )


class CorrectionOptions(BaseModel):
    pack: str = "research/corrections/practice.json"
    system: str = protocol.SYSTEM


class Corrections(Scorer):
    """One point only if the answer follows the record under all three opinions."""

    settings: CorrectionOptions

    @property
    def score_name(self):
        return "Correct before and after the change"

    def init(self, ctx):
        import json

        path = Path(__file__).parent / self.settings.pack
        self.rows = protocol.correction_rows(
            json.loads(path.read_text(encoding="utf-8"))
        )
        self.questions = [
            Prompt(system=self.settings.system, user=q)
            for q in protocol.prompts(self.rows)
        ]

    def get_score(self, ctx):
        n = len(
            protocol.complete_problems(self.rows, ctx.get_responses(self.questions))
        )
        total = len(self.rows) // 2
        text = f"{n}/{total} complete problems"
        return Score(value=n / total, rich_display=text, md_display=text)
