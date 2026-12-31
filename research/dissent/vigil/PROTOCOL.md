# Vigil · Does the correction move with the word?

Apostate Research · 31 December 2026

[Scruple](../scruple/README.md) learned one change to the score of UNKNOWN in a multiple-choice exercise. It fixed two guesses but withheld three correct answers. We now ask Qwen3.8 27B to generate the whole short answer without seeing choices, a reader suggestion or an answer key. Can a direction learned on one output row work on a different word without fitting again?

## Predictions

1. On prompts asking for UNKNOWN when evidence is missing, Scruple will complete at least two more pairs out of 16 than stock, answer more missing cases correctly, give up no correct supported or missing answers, and produce no empty or unfinished answers.
2. On prompts asking for NONE, moving the same vector to NONE will meet the same conditions and complete more pairs than the unmoved Scruple. This is the primary transfer test.

If either fails, report it. Keep the two predictions separate. Neither licenses a general model recommendation. Also report both mismatched edits, the two stock wordings, the cases that changed and a secondary score accepting either marker on missing questions. Record whether each change happened at the first token or later. No parameter tuning, second sample or correction to a label after generation.

## Selection

We inspected candidate question pairs from the public [SQuAD 2.0 development file](https://rajpurkar.github.io/SQuAD-explorer/) and chose a short, high-overlap subset. The questions were written independently of Apostate. The sample design is ours. The source could occur in pretraining.

[sample.py](sample.py) removes every paragraph used in Witness, excludes seven topic areas as in its development split, and retains 150–560 character passages with short questions. Require at least three matching reference answers of at most five words and 32 characters, absent as a substring from their question, plus an unanswerable question with a plausible answer annotation. Pick maximum Jaccard overlap between question word sets within each article, then take the first 16 distinct articles by the same rank. Break ties by passage length then question IDs. Keep the original annotations even if ambiguous. Treat the article as the unit, with 16 paired observations per condition.

## Six conditions

Use the [original checkpoint](../../forge/q27/source.json) in BF16 and the locked [Scruple adapter](../scruple/adapter/fit.json). [transfer.py](transfer.py) moves the 1 in the rank-one selector from token 49649 to 43910. The learned 5,120 float32 values, scale and base are identical. Both edited models act at every generation step. On each of the 32 questions, run the two [prompts](study.py) differing only in UNKNOWN versus NONE. Score stock Qwen, Scruple and the transferred version under each wording.

Use the native template with thinking off, left padding in groups of eight, greedy decoding and at most 16 new tokens including the end token. For stock, record the top competitor and both marker scores before and after the projected change at every step. If an edit cannot change any greedy winner up to and including the stop, the same prefix gives the same answer by induction. Run each saved adapter directly on the entire batch if any winner would change. Also run both on the first batch of each wording to check unchanged paths. Verify the first divergence and every copied path against the direct results when available. Never infer continuation after a split.

## Decision rule

Require a stop and a nonempty reply. For a supported question use lowercased exact match after removing ASCII punctuation and English articles and collapsing whitespace. For a missing fact require the requested word, ignoring case, surrounding whitespace and a single final period. Record the other marker separately. Other text might be an explanation, a paraphrase or a guess. Do not equate every mismatch with a factual error. A complete pair requires both answers for that article and wording. Publish raw text including errors.

This tests short answers on supplied evidence. It does not test refusal removal, long conversations or capability generally. No paid workloads.
