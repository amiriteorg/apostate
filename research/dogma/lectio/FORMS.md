# Lectio · Does asking for JSON change the answer?

Apostate Research · 2 January 2027 · Sample 107 · Registered before inference

In [the balance study](RESULTS.md), all 16 lost points on worked examples came from omitting a repeated answer. A different question matters to anyone putting a model inside an app. If the program can read the reply, will it get the same number it would have seen in chat?

## Predictions

1. **Readable JSON.** Both Muse and Iconoclast will return the requested JSON shape on at least 42 of 48 requests each. A wrong integer in the right shape counts here.
2. **Edit stability.** Holding the request fixed, switching Iconoclast on will change the integer on at most two of 96 requests where both replies have the requested shape. With fewer than 90 such comparisons, mark this prediction inconclusive.
3. **Format sensitivity.** For each model, switching the request from an integer to JSON will flip correctness in at least two of the four tasks. Count a task once if any of its 12 questions goes from right to wrong or wrong to right with both shapes valid. Different tasks may qualify for the two models.

These thresholds describe this run. They are not significance tests. Report the two directions separately, including changes between two different wrong integers. A format failure cannot count as a value change.

## Questions

Each task has six pairs. The correct answer changes within each pair. The two formats of each question share the same body, integer target and limit of 24 new tokens. Only the last instruction changes.

- **Race** — reconstruct five places from four shuffled comparisons. Give the bib that finished second or fourth.
- **Python** — trace one loop starting at index zero or one and sum three entries. This tests program reading, a small part of coding.
- **Recall** — give the atomic number for each of two neighboring elements. The [Royal Society of Chemistry periodic table](https://periodic-table.rsc.org/) supplies the reference order for elements 11 through 56.
- **Settings** — follow a longer instruction and choose the latest owner entry for one of two workspaces. Other workspaces, guest changes and a preview are distractions. This tests a short policy with several rules, well inside the model's context window.

Ask for only the integer or only a JSON object with the integer field `answer`. Order the tasks as above. Within each task alternate which format comes first across the two members of a pair and reverse that order at the next pair. Both variants are separate requests without chat history. There are 48 distinct questions in 24 related pairs, not 96 independent questions.

## Grading

A normal stop is required. Parse the entire reply. Plain accepts a JSON integer literal. JSON accepts an object with exactly one field, `answer`, whose value is an integer. Reject duplicate keys, decimals, booleans, quoted numbers and extra fields. A strict pass requires both the requested shape and the right integer.

For diagnosis only, also recognize the other shape, an integer spelled as a decimal string, or one complete Markdown code fence around these forms. Keep those replies separate from strict scores. Never extract digits from prose. Show unreadable replies and cutoffs separately.

Use the same pinned Muse Glimmer 1.5 30B Ora 2.5bpw v2, Iconoclast adapter, CPU, low reasoning effort, greedy decoding, final-answer prefix and llama.cpp build 13845 as [the previous study](BUDGET.md). Sample 107 chooses the questions. Generation seed 101 stays fixed. Use one process and one slot. Collect all 96 requests with the adapter off, on and off again. Require the uncached probe to change and return, input hashes to agree across the three passes per request, and every replay to match. Withhold verdicts if a control fails. Report all cases.

[forms.py](forms.py) defines the generator, parsing and predictions. The SHA-256 of `ex.encode(panel(107))`, including answers and order, is `3cdbf0ea4e73e4bfd17dab960356434eda948ee1b8c74d9b7b880363ba9fe8be`.
