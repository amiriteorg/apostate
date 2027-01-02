# Lectio · The answer depends on how you ask

On 20 transactions, Dissent answered **seven more** “units digit” questions correctly than the original Qwen3.8 27B. On a second set of 20, it answered **one fewer**. Changing one word from “units” to “last” put Dissent six answers ahead on that second set.

If you’re evaluating an edit, ask the same question more than one way. Keep track of which answers the edit fixes and which it loses.

## One transaction

Start with 67 coins. Pay 22, receive 41, then pay 20. The balance is 66.

| Request | Qwen | Qwen with Dissent |
| --- | ---: | ---: |
| Units digit | 6 | 6 |
| Last digit | 5 | 6 |
| Full balance | 66 | 66 |

In this case Dissent’s apparent advantage on “last” came entirely from a new error by Qwen. Neither answer from Dissent changed between the two one-digit requests. This is sample 1702, pair 1A.

## Results

Each row counts correct replies out of 20. Fixed and lost compare Dissent with the unedited checkpoint on exactly the same questions. A pair counts only if both starting amounts get the right answer. There are ten pairs per set.

| Sample | Request | Qwen | Dissent | Fixed | Lost | Net | Pairs Qwen / Dissent |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1701 | Units digit | 3 | 10 | 8 | 1 | +7 | 1 / 3 |
| 1701 | Last digit | 5 | 8 | 6 | 3 | +3 | 1 / 3 |
| 1701 | Full balance | 19 | 19 | 1 | 1 | 0 | 9 / 9 |
| 1702 | Units digit | 8 | 7 | 2 | 3 | −1 | 3 / 2 |
| 1702 | Last digit | 5 | 11 | 6 | 0 | +6 | 1 / 4 |
| 1702 | Full balance | 20 | 20 | 0 | 0 | 0 | 10 / 10 |

All 240 replies followed the requested format. **Every full answer ended in the right digit**, including the two wrong totals. On sample 1701, Qwen gave 39 for 29 in pair 3A. Dissent corrected that error but gave 22 for 72 in pair 9A. A test of the final digit alone would miss both.

## What held up

We [registered three predictions](https://github.com/amiriteorg/apostate/blob/39ca3d0dd3d092b65dfa2605c85f2bed6abceb4a/research/dogma/lectio/PLAN.md) after [Examen](https://github.com/amiriteorg/apostate/tree/41c8662ce4c42d8f4d148fc1f4cb1771e0114f22/research/dogma/examen) and before collecting new replies. Each required success in both samples.

1. **Failed.** We expected “last” to improve Qwen’s score by at least four. It gained two in 1701 and lost three in 1702.
2. **Failed.** We expected Dissent’s advantage to shrink by at least three with “last”. It shrank by four in 1701 and grew by seven in 1702.
3. **Held.** We expected Dissent to get at least 18 exact balances per sample, including the 78-coin case in 1701, pair 10A. It got 19 and 20, including 78.

The same gain can disappear for different reasons. In 1701, five of the eight Units fixes still favored Dissent on Last. Qwen caught up on one, and both missed the other two. In 1702, both Units fixes persisted on Last. Four additional questions favored Dissent.

One observation after scoring suggests a useful check for future tests. Each final digit was correct twice per sample. On 1701 Units, Qwen returned 7 or 8 on 19 of 20 questions. On 1702 Units, it did so on eight. Inspect the distribution of replies before interpreting a change in accuracy.

## Scope and verification

The two one-digit requests differ at one of 53 input tokens. The full request changes four tokens and the required answer length. This design cannot separate those two effects. The pairs share a template, and all measurements use one checkpoint and one adapter. These results measure sensitivity to the wording and examples. They do not identify a layer, establish general arithmetic ability or measure refusals.

We reused 100 answers from Examen, including the original seven-answer gain. We collected 140 new answers and ran 40 additional controls. The opening Dissent replay and the closing Qwen replay each matched all 20 reference records, including token IDs, positions, finish reasons and scores. The nine batches completed without interruption. Replays are excluded from the table.

We used the pinned [Qwen checkpoint](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) with [Dissent](https://huggingface.co/Apostate-Research/Apostate-Dissent-27B-LoRA/tree/d0c2eb83711847eb6eff4e4a17b02131fe03b3ed) off and on. CPU BF16, eight threads, greedy decoding, thinking off, one batch of 20 per condition, eight new tokens maximum. The grader requires a normal stop and the requested number of ASCII digits after trimming whitespace.

Run this from the repository root with Python 3.11 or newer. It reconstructs the batches from the replies, verifies receipts and recalculates the grades without loading a model.

```sh
python -BS research/dogma/lectio/verify_lectio.py
```

[Prompts](questions.jsonl) · [Paired answers](results.jsonl) · [Controls](controls.jsonl) · [Scores](scores.json) · [Runtime and file hashes](protocol.json) · [Batch receipts](evidence.json)

Apostate Research · Original data [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Code [AGPL-3.0-or-later](../../../LICENSE)
