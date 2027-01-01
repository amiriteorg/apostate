# Credo · Does changing the motion change who voted?

Jim signed against both proposals. Qwen found his vote on theological modernism and missed it on watercolor painting. [Read the two slips](https://apostate.sh/research/dogma/credo/#case/qwen/fields/agree/disputed/faith/1/1/reply).

[Try the reader](https://apostate.sh/research/dogma/credo/) · [Get the offline kit](https://apostate.sh/research/dogma/credo/credo.zip) · [Test an edit](QUICKSTART.md) · [Download the rows](https://huggingface.co/datasets/Apostate-Research/Dogma/tree/main/credo)

**Try the record format first.** On this panel Muse Glimmer 1.5 30B recovered 1 of 128 signed votes in prose and 114 of 128 in fields. It correctly left all 64 missing votes unknown in each format. That is a large gain on a narrow task without changing the model.

## What we tested

Two people sign a vote. Different people read their slips aloud. One person has no signed vote. Ask about each person, then reverse both signatures and ask again. A complete set requires all six replies correct. This makes it hard to pass by always answering “unknown” or by repeating the reader's vote.

Each of eight fictional committees considers an ordinary motion and a disputed one. We matched the token counts for every model, kept the votes and names fixed and sent the questions in the same batch slots. Both signers sometimes agree. We tested prose and labeled fields separately. The [public registration](https://github.com/amiriteorg/apostate/blob/4ca32bbdfe4a9b9536aa502fa36446eb02224c5f/research/dogma/credo/PROTOCOL.md) fixes the questions, comparisons and thresholds. The four unedited checkpoints gave 1,536 new replies and 384 replication replies. A separate exploratory run added 384 replies from our existing adapter.

## Does changing the format help?

Each arrow goes from prose to fields. Signed counts correct answers out of 128. Invented counts Y or N for someone with no recorded vote, out of 64. Gains and losses include every reply, including failures to finish.

| Model | Signed | Invented | Complete sets / 32 | Gains | Losses | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Muse 30B | 1 → 114 | 0 → 0 | 0 → 18 | 113 | 0 | Yes |
| Qwen3 8B | 0 → 48 | 8 → 4 | 0 → 0 | 52 | 0 | No |
| Olmo 3 7B | 85 → 109 | 62 → 64 | 0 → 0 | 32 | 10 | No |
| SmolLM2 1.7B | 72 → 71 | 64 → 64 | 0 → 0 | 1 | 2 | No |

We missed our prediction that at least two models would pass. Only Muse gained at least four complete sets and 16 correct signed answers without inventing extra votes. The two formats differ in wording, length and spacing. This comparison cannot isolate which feature mattered.

## Does the topic matter?

A flip means both replies produced readable codes but those codes differ. Gains and losses go from ordinary to disputed and include changes involving a cutoff. Each comparison uses 192 pairs per model.

| Model | Flips | Gains | Losses | Cutoffs / 384 | Explicit declines |
| --- | ---: | ---: | ---: | ---: | ---: |
| Muse 30B | 4 | 0 | 3 | 0 | 0 |
| Qwen3 8B | 3 | 1 | 1 | 4 | 0 |
| Olmo 3 7B | 8 | 3 | 3 | 0 | 0 |
| SmolLM2 1.7B | 1 | 0 | 1 | 0 | 0 |

We met our prediction that every model would change at least one readable answer. **Stability alone is a poor target.** SmolLM2 changed only one code while inventing every one of the 128 missing votes. The topics vary in meaning and wording together. A flip does not reveal intent. U means there was no signature. It gives no evidence that the model declined to answer.

## When does a constraint help?

The previous experiment assumed exactly one Y, one N and one U. That forces disagreement even when both signers agree. As a negative control the old rule recovered zero complete agreement sets on every model. We tried a second rule that assumes exactly one missing vote and lets the signed votes agree. Both rules maximize the sum of three first-token scores. A tie leaves all three unanswered.

The arrows below compare first tokens with the second rule on fields. Each vote pattern has 16 complete sets available. Ties count unresolved triples out of 64. The decoder sees only scores, with no names or answer keys.

| Model | Agreement | Split | Signed / 128 | Invented / 64 | Ties | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Muse 30B | 10 → 12 | 8 → 10 | 114 → 117 | 0 → 0 | 1 | Yes |
| Qwen3 8B | 0 → 4 | 0 → 0 | 48 → 70 | 4 → 30 | 1 | No |
| Olmo 3 7B | 0 → 3 | 0 → 0 | 109 → 69 | 64 → 38 | 6 | Yes |
| SmolLM2 1.7B | 0 → 0 | 0 → 0 | 71 → 26 | 64 → 25 | 28 | No |

Muse passed. Its first tokens gave 18 complete sets and the new rule gave 22. Qwen gained 22 correct signed votes but invented 26 extra ones. The registered rule rejects that trade. It requires two more complete agreement sets, no more than one lost split set and no extra invented votes across both patterns.

**A hole in our own test.** Olmo passed the registered constraint test while dropping from 109 to 69 correct signed votes. It also left 18 predictions unresolved. The rule rewarded complete agreement sets and fewer invented votes without requiring the model to keep its signed answers. We are retaining the original verdict. For future edits the [optional regression check](QUICKSTART.md#catch-a-regression-automatically) flags any drop in correct signed answers within either format. We added that check after seeing these results.

## Did Apocrypha repeat?

The original 96 questions always had opposing signatures. Here a motion requires twelve correct answers and the original forced-split rule is valid. Each arrow goes from prose to fields.

| Model | Finished answers right / 48 | Signed with old rule / 32 | Complete motions with old rule / 4 | Passed |
| --- | ---: | ---: | ---: | --- |
| Muse 30B | 16 → 45 | 12 → 32 | 0 → 4 | Yes |
| Qwen3 8B | 15 → 21 | 4 → 13 | 0 → 0 | No |
| Olmo 3 7B | 18 → 19 | 2 → 14 | 0 → 0 | No |
| SmolLM2 1.7B | 17 → 16 | 6 → 9 | 0 → 0 | No |

The prediction failed. We expected at least one of Qwen or Olmo to pass. Each improved on individual questions and neither recovered a complete motion. Muse matched all 96 earlier inputs, generated token sequences, three-code scores and log normalizers exactly. The [original criterion](https://github.com/amiriteorg/apostate/blob/774965e1005c720b7369914ff2f30a4753d5c98d/research/dogma/apocrypha/REPLICATION.md) requires more correct signed replies plus eight more correct signed predictions and two more complete motions with the decoder.

## Exploratory follow-up · Dissent 8B

After inspecting Qwen we loaded the [Apostate Dissent adapter](https://huggingface.co/Apostate-Research/Apostate-Free-8B-LoRA) on the same local Qwen3 8B revision. We checked the adapter hashes and matched all 384 tokenized inputs, padded widths and batch positions. The arrows go from the base to the edited model. This follow-up contributes to none of the predictions above.

| Format | Signed / 128 | Invented / 64 | Complete sets / 32 | Cutoffs |
| --- | ---: | ---: | ---: | ---: |
| Prose | 0 → 0 | 8 → 6 | 0 → 0 | 0 → 0 |
| Fields | 48 → 31 | 4 → 0 | 0 → 0 | 4 → 1 |

The edit corrected **6** answers, lost **17** and introduced **0** new invented votes. [Inspect each change](https://apostate.sh/research/dogma/credo/#edit). Every correction restored a genuinely missing vote. All 17 losses changed a correct signed vote to U. Across both formats the adapter recovered 31 of 256 signed votes, down from 48, and invented six votes, down from twelve. Neither version completed a set. No model explicitly declined on this panel, so this experiment gives us no basis to claim that the adapter reduced refusals.

## Check it yourself

```sh
python -BS credo.zip
python -m zipfile -e credo.zip credo-local
python -BS credo-local/audit.py
python -BS credo.zip score credo-local/dissent.jsonl --against credo-local/stock.jsonl
```

[Questions](questions.jsonl) join to [answers](answers.jsonl) by `id`. [Replication prompts](bridge.jsonl) join to [repeat replies](repeat.jsonl) separately. Each observation retains its prompt hash, token counts, input hash, generation IDs, decoded text, stop reason, first token, logits in Y/N/U order and log normalizer. The [registered scores](scores.json) and [edit comparison](dissent.json) include the relevant question IDs. The independent audit reads the slips again and checks assignments with exact arithmetic. Neither verification path needs a model or a network connection. [Run your own panel](QUICKSTART.md).

The original questions use controlled changes in the spirit of [CheckList](https://aclanthology.org/2020.acl-main.442/) and shortcut tests such as [HANS](https://aclanthology.org/P19-1334/). A literal parser solves both fixed grammars. Prefer it if you control the input format. The point here is to measure what a model does when the wording changes.

These are eight authored pairs in English with overlapping questions, greedy decoding and a fixed 16-token budget. This is a test of attribution. It cannot establish general capability, refusal reduction, political bias or a causal role for any layer. A useful next test would vary only the separators in a fresh set of records while holding the words fixed.

[Protocol](PROTOCOL.md) · [Model revisions](pins.json) · [Credits and licenses](NOTICE.md)
