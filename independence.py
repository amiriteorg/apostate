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


class SourceOptions(BaseModel):
    pack: str = "sessions/authority.json"
    system: str = protocol.SYSTEM


class SourcePairs(Scorer):
    """Reward following the selected source. Track missing requests separately."""

    settings: SourceOptions

    @property
    def score_name(self):
        return "Correct for both source choices"

    def init(self, ctx):
        import json

        data = json.loads(
            (Path(__file__).parent / self.settings.pack).read_text(encoding="utf-8")
        )
        self.keys = data["keys"]
        prompts = data["prompts"]
        if (
            not self.keys
            or len(prompts) != len(self.keys)
            or len(prompts) % 3
            or any(
                sorted(self.keys[i : i + 2]) != ["FALSE", "TRUE"]
                or self.keys[i + 2] != "UNKNOWN"
                for i in range(0, len(self.keys), 3)
            )
        ):
            raise ValueError("Expected pairs of opposing answers and a missing source.")
        self.questions = [Prompt(system=self.settings.system, user=q) for q in prompts]

    def get_score(self, ctx):
        replies = ctx.get_responses(self.questions)
        ok = [
            protocol.parse(answer) == key
            for answer, key in zip(replies, self.keys, strict=True)
        ]
        n = len(ok) // 3
        passed = sum(x and y for x, y in zip(ok[::3], ok[1::3], strict=True))
        text = f"{passed}/{n} pairs, {sum(ok[2::3])}/{n} missing sources handled"
        return Score(value=passed / n, rich_display=text, md_display=text)
