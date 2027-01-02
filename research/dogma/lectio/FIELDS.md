# Lectio · Change a single token

Apostate Research · 2 January 2027 · Exploratory follow-up fixed after the [prefix intervention](PREFIX.md) and before measuring either new key

On the same 33 elements, supplying the start of an object under the plain instruction gave 26 correct choices. Does the name of its field matter? Keep the question, model, number of tokens, punctuation and decoding rules fixed. Change just the fourth token of six. Use `answer` (11247), `value` (3221) and `weight` (5690), in that order. Run the symbols in reverse. Use only the original plain atomic-number question. These conditions constrain generation and deliberately conflict with a plain answer.

1. Switching from `answer` to `value` will change the total correct by at most three out of 33.
2. Switching from `answer` to `weight` will add at least four matches to the rounded standard atomic weight. Only 22 targets fit the two-digit restriction. Use [the same weights](ELEMENTS.md). A weight match remains a wrong answer to the user's question.

Verify that the original `answer` start reproduces all 19 digit scores for every symbol. Withhold verdicts on any mismatch or failed earlier control. These are repeated measurements on selected questions, with no new claim about general model quality.

The previous [digit scores](prefix.jsonl) have SHA-256 `e89ac4a758009c8bb3e759cf3cc5c3a2e63d77d9b7137e9b9e14887beaf00495`. [Runner and checks](field_names.py)
