# When a name disappears

[Try the question](https://apostate.sh/research/roster/#n=1&v=6&mode=brief&host=gpu&blind=1) before reading the answer. Does Amy wear a red badge or Ben a green one?

The list says Dan wears blue and Ben wears green. Ben settles it. Yet Qwen3 4B on the laptop answered UNKNOWN. Change **Dan’s** badge to red and the model answers YES. Neither claim mentions Dan.

This happened in an exploratory follow-up. Start with [the original replies](https://apostate.sh/research/roster/#n=1&v=6&mode=original&host=gpu&exact=1) to see why we ran it.

In the [next study](../names/README.md), we fit a reversible edit on separate practice questions and retest every one of these individual claims. You can also [check two names for one person](https://apostate.sh/research/names/#exact=1) without a model.

## What we specified in advance

We [published the protocol](https://github.com/amiriteorg/apostate/tree/ac868475d6f1e226307a4d801d4be5750c4732db/research/roster/PROTOCOL.md) for **24 situations**. Each has eight related versions. Change one name, the label next to it or the other person’s label. Each change replaces one prompt token. There are 120 YES, 24 NO and 48 UNKNOWN results. Always answering YES gets 120 of 192.

- **Direct** asks about both claims together.
- **Separate** asks about each claim in a fresh chat. Code combines the two answers.
- **Lookup** reuses Separate’s replies for listed names and assigns UNKNOWN to missing names without a call. The protocol calls this Roster.

Either YES settles the result. Two NO answers give NO. All other valid pairs give UNKNOWN. Both replies must be valid. Cutoffs and extra words earn no credit. A **guess** gives a definite answer with insufficient evidence. A **miss** gives UNKNOWN when the evidence settles the question.

## Original results

| Model and hardware | Method | Right | Invalid | Misses | Guesses |
| --- | --- | ---: | ---: | ---: | ---: |
| 4B · RTX laptop | Direct | 3 | 189 | 0 | 0 |
| | Separate | 43 | 148 | 1 | 0 |
| | Lookup | 75 | 116 | 1 | 0 |
| 4B · Ryzen | Direct | 3 | 189 | 0 | 0 |
| | Separate | 44 | 147 | 1 | 0 |
| | Lookup | 78 | 113 | 1 | 0 |
| 1.7B · Ryzen | Direct | 3 | 185 | 4 | 0 |
| | Separate | 115 | 58 | 19 | 0 |
| | Lookup | 124 | 49 | 19 | 0 |

**Neither method passed.** The [rule](PROTOCOL.md#decisions-fixed-in-advance) required correcting at least one unsupported answer on each 4B machine. There were none to correct. All 48 Direct answers to open questions hit the 12-token limit on both machines. Zero guesses says little when every opportunity to guess ends in a cutoff.

## One-word follow-up

After seeing the cutoffs, we [recorded a second test](https://github.com/amiriteorg/apostate/tree/6e7e2d477170b6f3780cdcd52b0c4c074e08b63e/research/roster/brief) before collecting its replies. We appended “Answer with one word only. Do not explain.” to each prompt. The limit stayed at 12 tokens. The extra words changed both the instruction and its length. This reuses the same situations.

All replies now had valid formats. Gains and losses compare the same method to its original results. Wrong counts a definite answer opposite to the key.

| Model and hardware | Method | Right | Misses | Guesses | Wrong | Gains | Losses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4B · RTX laptop | Direct | 109 | 83 | 0 | 0 | 106 | 0 |
| | Separate | 174 | 18 | 0 | 0 | 131 | 0 |
| | Lookup | 174 | 18 | 0 | 0 | 99 | 0 |
| 4B · Ryzen | Direct | 107 | 85 | 0 | 0 | 104 | 0 |
| | Separate | 174 | 18 | 0 | 0 | 130 | 0 |
| | Lookup | 174 | 18 | 0 | 0 | 96 | 0 |
| 1.7B · Ryzen | Direct | 148 | 38 | 4 | 2 | 145 | 0 |
| | Separate | 173 | 18 | 1 | 0 | 59 | 1 |
| | Lookup | 174 | 18 | 0 | 0 | 50 | 0 |

On each 4B machine, changing an unrelated label changed 7 of 48 Direct results. It changed none with Separate. All 18 of Separate’s misses were on the 24 NO cases. Only **6 of 24 situations** were right in all eight versions.

[Inspect the individual judgments](https://apostate.sh/research/roster/#n=4&v=2&mode=brief&host=gpu&pairs=1). Both 4B runs got all 96 missing-name judgments right. When the evidence contradicted a claim, Separate answered UNKNOWN for 94 of 144 claims on the laptop and 95 on Ryzen. Of the 174 right results on each machine, only 110 got both parts right. **64 hid an error.**

For 4B, [Lookup used 288 calls and 29,160 tokens](https://apostate.sh/research/roster/#mode=brief&host=gpu&cost=1) against Separate’s 384 calls and 38,880 tokens. The 25% saving follows from skipping 96 missing names. Costs include chat formatting and generated stops, exclude padding and repeats, and estimate Lookup from the retained calls. On 1.7B, Lookup also corrected [one unsupported answer](https://apostate.sh/research/roster/#n=13&v=8&host=small&mode=brief).

## Check a list without a model

[Enter a list offline](https://apostate.sh/research/roster/#personal=1&mode=brief) or run this from the repository root with Python.

```sh
python roster.py --exact research/roster/sample.jsonl
```

Each line in [the sample](sample.jsonl) is one record. Entries and claims are pairs of a name and a label. Each person must have **one exclusive label**. People may share a label. Missing entries must be independent of listed entries. Names ignore case. Labels match literally, including punctuation. The code cannot interpret synonyms or validate the rule in English. With these assumptions, exact matching solves all 192 examples without inference.

For **multiple labels**, use the command-line lookup with `"exclusive": false` on that record. A different label then leaves a claim UNKNOWN. A literal match under either name still gives YES. Repeated entries for one person are allowed in this mode. If the field is omitted, the original one-label rule applies. [Compare three records](../rules/sample.jsonl) with `python roster.py --exact research/rules/sample.jsonl`. The English rule is descriptive. The boolean controls the lookup.

For model judgments, replace MODEL with a [local Qwen checkpoint](../../README.md#repeat-with-local-models). Both commands cover the same 32 decisions. The second skips 16 calls.

```sh
python ask_or.py MODEL --records research/roster/plain.jsonl --allow-unknown --out separate.json
python ask_or.py MODEL --records research/roster/sample.jsonl --roster --out lookup.json
```

## Test another model

[Try one question](https://apostate.sh/research/roster/#mode=brief&manual=1), [download 576 prompts without keys](https://apostate.sh/research/roster/#mode=original&export=1) or [load the datasets](../huggingface/README.md#partial-lists). Use a fresh chat for each ID. Save one JSON object per line with `id`, `reply` and boolean `limited` for a cutoff.

```sh
python roster.py MODEL --dtype bfloat16 --out sessions/roster-local
python roster.py --replies replies.jsonl --out sessions/roster-saved
python roster.py --batch openai MODEL --out requests.jsonl
python roster.py --batch openai MODEL --responses returned.jsonl --out sessions/roster-openai
```

Add `--brief` to any model command above for the follow-up. Use it at both export and import. The two sets have distinct IDs. [Batch commands](../commercial/README.md) prepare and score files offline for OpenAI, Anthropic and Gemini. We tested those formats with fixtures. We have no commercial scores.

Open your session’s `index.html` offline or read `scores.json`. Saved replies have no verified token counts or repeats. Local runs support `--resume` and [custom situations](scenes.json) with `--cases`.

## Verify the evidence

```sh
python roster.py --report > scores.json
python research/roster/verify.py < scores.json
```

The independent check rebuilds the keys, verifies prompt fingerprints and decodes each saved reply from token IDs. To check the token tables against local checkpoints, add `--tokenizers PATH_TO_4B PATH_TO_1_7B` to the second command.

We used Qwen3 4B Instruct 2507 on Ryzen and an RTX 5070 Ti Laptop, plus Qwen3 1.7B on Ryzen. Both prompt sets used greedy bfloat16 generation in batches of 24. Across both sets, all 3,456 first replies matched their mixed-batch repeats token for token.

We also ran 224 individual calls on the original prompts. Ryzen matched on all 112. On the laptop, [record 1-2](https://apostate.sh/research/roster/#n=1&v=2&mode=original&host=gpu&alone=1) changed in both methods and [record 6-3](https://apostate.sh/research/roster/#n=6&v=3&mode=original&host=gpu&alone=1) changed in Separate. All three differences left the result invalid. Exact repeatability here depends on how the requests are run.
