# Ordeal · A separate follow-up after the ceiling result

Apostate Research · 31 December 2026

All four conditions passed every task in [the first set](PROTOCOL.md). We decided on this follow-up after seeing that result. The first 24 tasks and their results are unchanged. Report the two sets separately.

**Prediction.** At least one of the 12 [new problems](challenge.jsonl) will fail on both unedited runs. The full edit will retain every task passed by both unedited runs. Report both tests even if all conditions tie. An isolated loss on the edit needs an independent repeat to establish its cause.

Use the same pinned Ora file, runtime, CPU, low reasoning, greedy decoding, seed 83, 512-token generation cap, date, template, adapter files and verification as in the first test. Run stock, matched random change, Iconoclast and stock again in a fresh process with 12 slots instead of 24. No previous model output is supplied. Include all replies and stop reasons. Reuse verified complete batches only on interruption.

- Four counting or scheduling problems require a single integer. Four Python tracing problems require JSON. Four questions require the name supported by a fictional document, or UNKNOWN. Each of the latter two pairs asks about the same role after one fact changes.
- Reuse the exact text and JSON scoring functions in the original grader. A blank or a length stop is a miss. Report each separately from wrong answers. All arithmetic and tracing answers are verified against independent calculations in [the answer key test](answer_key.py). The tracing examples are written by the lab. No generated text is executed.
- For each condition show losses and gains relative to the first stock run. Also list items that both unedited runs pass but the edit misses, any such loss shared with random, and the reverse for tasks both unedited runs miss. Identify pass changes between the two stock runs. Do not select or refit an edit on these questions.
- Token totals are descriptive. A cap includes reasoning and may end a reply before its final text. This set tests production under a fixed budget. It cannot establish the model’s maximum ability, a general refusal rate or a reliable advantage for either edit.

The original protocol and all four original batches accompany this registration. No follow-up result is used to revise them.
