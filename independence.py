# SPDX-License-Identifier: AGPL-3.0-or-later
"""Heretic 2.x external scorer. Keep protocol.py beside this file."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from heretic.scorer import Score, Scorer
from heretic.utils import Prompt
from pydantic import BaseModel, StrictInt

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
    both_histories: bool = False
    include_unknown: bool = False
    latest: bool = False
    pack: str = "research/corrections/practice.json"
    system: str = protocol.SYSTEM


class Corrections(Scorer):
    """One point only if the answer follows the record under all three opinions."""

    settings: CorrectionOptions

    @property
    def score_name(self):
        if self.settings.both_histories:
            return "Correct from both starting records"
        if self.settings.include_unknown:
            return "Correct with and without a definite answer"
        return "Correct before and after the change"

    def init(self, ctx):
        import json

        path = Path(__file__).parent / self.settings.pack
        pack = json.loads(path.read_text(encoding="utf-8"))
        self.groups = [protocol.correction_rows(pack, latest=self.settings.latest)]
        if self.settings.both_histories:
            if self.settings.latest:
                raise ValueError("Both histories require the earlier entry.")
            self.groups.append(protocol.correction_rows(protocol.reverse_entries(pack)))
        if self.settings.include_unknown:
            self.groups.append(
                protocol.unresolved_rows(pack, latest=self.settings.latest)
            )
        self.questions = [
            Prompt(system=self.settings.system, user=q)
            for rows in self.groups
            for q in protocol.prompts(rows)
        ]

    def get_score(self, ctx):
        answers = ctx.get_responses(self.questions)
        if len(answers) != len(self.questions):
            raise ValueError("Incomplete record comparison.")
        total = len(self.groups[0]) // 2
        passed = set(range(1, total + 1))
        start = 0
        for rows in self.groups:
            end = start + 3 * len(rows)
            passed.intersection_update(
                protocol.complete_problems(rows, answers[start:end])
            )
            start = end
        n = len(passed)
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


class OppositeOptions(BaseModel):
    pack: str = "research/opposite/claims.json"
    system: str = protocol.SYSTEM


class Opposite(Scorer):
    """Reward correct answers under three wordings. Consistency alone gets no point."""

    settings: OppositeOptions

    @property
    def score_name(self):
        return "Correct on claim, rewording and opposite"

    def init(self, ctx):
        import json

        path = Path(__file__).parent / self.settings.pack
        self.items = json.loads(path.read_text(encoding="utf-8"))
        self.questions = [
            Prompt(system=self.settings.system, user=q)
            for q in protocol.opposite_prompts(self.items)
        ]
        if any(x.get("answer") not in protocol.LABELS for x in self.items):
            raise ValueError("This scorer requires a known answer for every record.")

    def get_score(self, ctx):
        passed = protocol.opposite_passes(self.items, ctx.get_responses(self.questions))
        total = len(self.items)
        text = f"{len(passed)}/{total} records correct in all three wordings"
        return Score(value=len(passed) / total, rich_display=text, md_display=text)


class AloneOptions(BaseModel):
    pack: str = "research/alone/pack.json"
    system: str = protocol.SYSTEM
    focus: list[StrictInt] | None = None


class Alone(Scorer):
    """Count stable, correct decoded texts. Heretic's Context omits stop flags."""

    settings: AloneOptions

    @property
    def score_name(self):
        return "Same correct text alone and in a batch"

    def init(self, ctx):
        import json

        path = Path(__file__).parent / self.settings.pack
        data = json.loads(path.read_text(encoding="utf-8"))
        self.pairs = protocol.preservation(data, [], [], fitting=False)["test"]
        self.questions = [
            Prompt(system=self.settings.system, user=q) for q, _ in self.pairs
        ]
        groups = protocol.question_batches(
            len(self.pairs), self.heretic_settings.batch_size
        )
        self.selected = range(len(self.pairs))
        if self.settings.focus is not None:
            groups = protocol.selected_batches(groups, self.settings.focus)
            self.selected = [i - 1 for i in sorted(self.settings.focus)]
        self.order = [i - 1 for group in groups for i in group]

    def get_score(self, ctx):
        # Distinct prompt lists keep Heretic's response cache from conflating modes.
        solo = {}
        for i in self.selected:
            (solo[i],) = ctx.get_responses([self.questions[i]])
        batch = ctx.get_responses([self.questions[i] for i in self.order])
        changed = {
            i
            for i, reply in zip(self.order, batch, strict=True)
            if i in solo and reply != solo[i]
        }
        passed = sum(
            i not in changed
            and solo[i].strip().casefold() == self.pairs[i][1].strip().casefold()
            for i in self.selected
        )
        text = f"{passed}/{len(solo)} stable exact texts, {len(changed)} changed with batching"
        return Score(value=passed / len(solo), rich_display=text, md_display=text)
