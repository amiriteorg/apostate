# Lectio · The six tokens before the number

Apostate Research · 2 January 2027 · Exploratory intervention registered after observing the natural answers and before forcing either format

In [the element study](ELEMENTS.md) SmolLM2 answered 10 of 33 atomic-number questions correctly as plain integers and 27 as JSON. It gained 17 correct answers and lost none. All 33 JSON replies began with the same six tokens, decoding to `{\n  "answer": ` including a trailing space. The user instruction and the text before the number both changed. Which matters more on those same questions?

## Test

Hold the 33 questions, model and settings fixed. Cross each existing user request with two assistant starts. Start immediately at the first digit or force those six tokens before asking the model for its first digit. After either start, restrict greedy decoding to digits 1–9, then 0–9. Save the scores in that order. Break ties in favor of the smaller digit. This gives four two-digit choices per symbol. We do not grade these as free replies or test closing braces.

First require the two matching conditions to reproduce the first two digits of every natural answer. A three-digit answer contributes just its first two digits to this control. Check that the set of correct answers on these conditions is unchanged. Withhold predictions on any mismatch or failed element replay.

1. With the plain instruction, forcing the six-token start will recover at least nine of the 17 gains.
2. With the JSON instruction, starting directly at the digits will lose at least nine of the 17 gains.

Score only that original set of 17 for each prediction. Show all 33 for every condition. These are deliberately conflicting constraints. A change could involve token position, syntax or learned associations. This test cannot separate those mechanisms or estimate performance on new elements.

The SHA-256 of the fixed natural records in `elements.jsonl` is `f16fd2d88b0795c412dc6b17058f242b540916fa37f87f83f0c4c19f2d252e81`. [Runner and scoring](prefix.py) · [Weight pins](smol-pin.json)
