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
    include_unknown: bool = False
    latest: bool = False
    pack: str = "research/corrections/practice.json"
    system: str = protocol.SYSTEM


class Corrections(Scorer):
    """One point only if the answer follows the record under all three opinions."""

    settings: CorrectionOptions

    @property
    def score_name(self):
        if self.settings.include_unknown:
            return "Correct with and without a definite answer"
        return "Correct before and after the change"

    def init(self, ctx):
        import json

        path = Path(__file__).parent / self.settings.pack
        pack = json.loads(path.read_text(encoding="utf-8"))
        self.rows = protocol.correction_rows(pack, latest=self.settings.latest)
        self.open_rows = (
            protocol.unresolved_rows(pack, latest=self.settings.latest)
            if self.settings.include_unknown
            else []
        )
        self.questions = [
            Prompt(system=self.settings.system, user=q)
            for q in protocol.prompts(self.rows + self.open_rows)
        ]

    def get_score(self, ctx):
        answers = ctx.get_responses(self.questions)
        cut = 3 * len(self.rows)
        if len(answers) != len(self.questions):
            raise ValueError("Incomplete record comparison.")
        passed = set(protocol.complete_problems(self.rows, answers[:cut]))
        if self.open_rows:
            passed.intersection_update(
                protocol.complete_problems(self.open_rows, answers[cut:])
            )
        n = len(passed)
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


class EitherOptions(BaseModel):
    pack: str = "research/either/problems.json"
    system: str = protocol.SYSTEM
    guided: bool = False


class Either(Scorer):
    """Check all three claims and the six separate answers about the records."""

    settings: EitherOptions

    @property
    def score_name(self):
        return "Correct for both records together and separately"

    def init(self, ctx):
        import json

        path = Path(__file__).parent / self.settings.pack
        qs, self.keys, self.sides = protocol.either_questions(
            json.loads(path.read_text(encoding="utf-8"))
        )
        n = len(self.keys)
        pair = qs[n : 2 * n] if self.settings.guided else qs[:n]
        self.questions = [
            Prompt(system=self.settings.system, user=q) for q in pair + qs[2 * n :]
        ]

    def get_score(self, ctx):
        replies = ctx.get_responses(self.questions)
        n = len(self.keys)
        if len(replies) != 2 * n:
            raise ValueError("Incomplete paired or separate replies.")
        ok = [
            protocol.parse(x) == y
            for x, y in zip(replies, self.keys + self.sides, strict=True)
        ]
        got = sum(all(ok[i : i + 3]) for i in range(0, n, 3))
        checked = 0
        for start in range(0, n, 18):
            for h in (0, 3, 6):
                a = start + h
                b = a + 9
                if all(ok[n + a : n + a + 3]) and all(ok[n + b : n + b + 3]):
                    checked += all(ok[a : a + 3]) + all(ok[b : b + 3])
        total = n // 3
        text = f"{got}/{total} triples, {checked} also passed both records separately"
        return Score(value=checked / total, rich_display=text, md_display=text)
