# Lectio · Can a clearer JSON request fix the format?

Apostate Research · 2 January 2027 · Follow-up to [Paired questions](PAIRS.md)

While the original Gemma run is still in progress we see Markdown fences in the first few JSON replies. We have seen both Muse runs. This follow-up reuses the 48 questions in sample 109. We have yet to collect replies to the new instruction. Keep the original grades and predictions unchanged.

## Three ways to handle the same task

1. **Original.** Grade Gemma's 48 original JSON replies strictly.
2. **Remove one fence.** Regrade the same bytes after removing at most one complete, unlabelled or lowercase `json` Markdown code block wrapper. Require a newline on each side of its content. Ignore surrounding whitespace. Accept only the original strict schema inside. No prose, quoted numbers, extra keys, partial output or guessed digits.
3. **Ask for bare JSON.** Append a single sentence to the original instruction, after one space. Grade the new replies strictly using the same schema.

> Return raw JSON on one line, without Markdown or code fences.

The schema requires a complete JSON object with exactly one integer field named `answer`. We continue to allow ordinary JSON whitespace. The main question is whether an app can parse the object as returned. Report line breaks separately.

## Predictions

- At least 40 of the 48 new replies will meet the strict schema, including incorrect integers.
- At least 40 of the 48 new replies will both meet the strict schema and give the same number as the original after optional removal of one fence. An unreadable reply on either side cannot count as agreement.

Report all three strict or adjusted counts, number changes in both directions, questions that could not be compared and fully solved pairs. These are related conditions on the same examples. A change could reflect several parts of the added instruction.

Use only the Gemma file and runtime from [the first registration](PAIRS.md), with the same template, 24-token limit and decoding settings in a fresh process. Keep the original order of the JSON questions. Repeat the first and last scenario of each task in reverse order, eight replies. Withhold these two verdicts if a Gemma replay disagrees in either run. Reuse the original plain answers where needed for the local example.

[bare.py](bare.py) freezes the change, parser and predictions. The SHA-256 of `ex.encode(bare.questions())` is `2c453b314ab6a95e56d1280932e2f77587d4db3838ca816c282de0265f1378e2`.
