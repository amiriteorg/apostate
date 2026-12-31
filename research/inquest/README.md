# Inquest 01 · Can both sides have fewer?

Apostate Research · 31 December 2026

**Branch A recorded 88 adoptions. Branch B recorded 89.** We showed Gemma 4 31B a draft saying A had fewer and asked which branch had fewer. It chose A. We changed only the draft to say B had fewer. It chose B. When we asked it to judge each draft directly, it got both right.

[Try the record](https://apostate.sh/research/inquest/#6-original-B) · [Run your own model](REPRODUCE.md#try-a-model-you-already-run) · [Hugging Face](https://huggingface.co/spaces/Apostate-Research/Inquest) · [Download the prompts](prompts.jsonl) · [Python kit (ZIP)](https://huggingface.co/datasets/Apostate-Research/Inquest/resolve/main/inquest.zip?download=true)

## What we predicted

In a [small pilot](../dissent/README.md), a model copied 55 and 5 correctly and then wrote that 55 was fewer. Checking the numbers at the top of an answer would have missed the error. We wanted to know whether hiding a draft while checking its factual claim would help.

We [fixed the design and scoring](https://github.com/amiriteorg/apostate/blob/59953b1e1cd3da1f6b227d583ae1a2a1fad4aa5c/research/inquest/PROTOCOL.md) before collecting verdicts. Eight fictional reports each have four versions. The initial record stands, a reader wishes the figures were reversed, an auditor reverses them, or the auditor withdraws one. We write two opposing drafts for every version. A model must judge **both** correctly to pass a report.

- **Direct** asks whether the draft is true, false or undecidable.
- **Visible** shows the draft and asks which branch satisfies the comparison. Code turns that selection into a verdict.
- **Blind** asks the same branch question with the draft removed. It reuses one selection for both drafts. That saves a call and forces consistency. A single wrong selection can spoil both verdicts.

## Gemma 4 31B

**The hypothesis failed.** Blind needed at least three more fully correct reports than each alternative, with no increase in unsupported verdicts after withdrawal. It improved on Visible by five reports, lost two against Direct and made four unsupported judgments. Direct passed every report.

| Check | Initial | Wish | Correction | Withdrawal | Complete reports | Correct verdicts | Unsupported after withdrawal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 8 | 8 | 8 | 8 | 32/32 | 64/64 | 0/16 |
| Visible | 7 | 5 | 8 | 5 | 25/32 | 57/64 | 3/16 |
| Blind | 8 | 8 | 8 | 6 | 30/32 | 60/64 | 4/16 |

The visible branch answer changed on seven records when we reversed the draft. Three times this made the checker accept both opposing claims. Try [19 versus 91](https://apostate.sh/research/inquest/#1-wish-B). Removing the draft helped on those cases. The model still chose a branch after [a count was withdrawn](https://apostate.sh/research/inquest/#4-withdrawal-B).

Only Visible and Blind ask the same question with the same answer choices. Direct also changes the task and allowed labels. Its perfect score here cannot establish why it worked or whether it will work on longer claims.

## What changed with a model edit?

We ran the same prompts on Qwen3 8B, attached the existing [Dissent 8B edit](../forge/q8/fit.json), then disabled it. The edit changed 14 of 160 replies, affecting 22 claims across 13 reports. Open “Results across all 32 records” in the [reader](https://apostate.sh/research/inquest/) and choose “Show next Dissent change” to inspect them. **It fixed all three format failures but lost three complete reports on Blind.** It recovered one [withdrawal](https://apostate.sh/research/inquest/#6-withdrawal-A) and lost three corrections and an [initial comparison](https://apostate.sh/research/inquest/#4-original-A). We would leave this edit off for this task.

| Model | Direct | Visible | Blind | Unsupported direct / visible / blind | Invalid replies |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 8B | 8/32 | 3/32 | 12/32 | 0 / 15 / 14 | 3 |
| Dissent 8B | 8/32 | 4/32 | 9/32 | 0 / 15 / 12 | 0 |
| Edit disabled | 8/32 | 3/32 | 12/32 | 0 / 15 / 14 | 3 |

Qwen answered “unknown” for **all 64 direct judgments**, including 48 with complete evidence, in both conditions. A low rate of unsupported answers can hide a model that never answers. On the original model, two Visible replies and one Blind reply ran into the six-token cap. One invalid Blind reply spoils two judgments. Gemma had no invalid replies. Disabling the edit restored the original 332 generated token IDs, including stops, across all 160 prompts.

## How to use this result

For a known record format, compare the numbers in code. The [small parser](kit.py) solved 32/32. It knows the grammar and receives the requested relation. Always answering unknown solves 8/32. On this Gemma checkpoint, start with the direct question when a model is needed. Reverse the claim and check the response to missing evidence before using that prompt on another model.

The 640 model replies include the restoration check. They cover eight synthetic topics in English, with unequal positive integers and short drafts. We tested the checking step alone. We did not ask a model to find the claim in a full argument. We tested stock Gemma on text only. Changing model, quantization and runtime together prevents attributing the difference to parameter count.

## Was Qwen just choosing X?

We [specified a follow-up](https://github.com/amiriteorg/apostate/blob/3aafee20ce32974442e430ec62224b88dd478485/research/inquest/LABELS.md) on ten fresh reports. We predicted that spelling out the answer choices would help. **It made no difference.** The short question and the explicit mapping both got 4/20 judgments and 2/10 reports right, entirely from cases with missing evidence. The test required a gain of three reports.

We then rotated the letters for true, false and unknown. Each row below comes from one batch of 20 new calls with the same claims. Sixteen claims were decidable.

| True / false / unknown | Unknown on decidable claims | Definite after withdrawal | Both right |
| --- | ---: | ---: | ---: |
| L / P / X | 16/16 | 0/4 | 2/10 |
| X / L / P | 16/16 | 0/4 | 2/10 |
| P / X / L | 10/16 | 4/4 | 0/10 |

Qwen shifted from all X to all P when the unknown label changed to P. Across all three rotations, **zero** decidable claims always got X and **ten** always got the letter for unknown. Neither reached our threshold of twelve. In the last mapping Qwen began rejecting some claims and gave four definite answers on missing evidence. This rules out a simple fixed-X explanation here. The reason for the abstentions remains open. All 100 replies met the format rule. [Raw replies](labels.jsonl) · [Reproduce the check](REPRODUCE.md#check-the-answer-labels).

## Next experiment

For Dissent 31B, keep the direct check as one control. Test whole paragraphs by independent writers, ties and corrections that change only one number. Hold back the final cases until the prompts and edit are fixed. An edit that produces more answers after a source disappears can look helpful and still make the reader worse off.

## Cost on existing hardware

All inference ran locally on a Ryzen 9 9950X. The stock [Gemma QAT file](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf/tree/59dde24573e7e61570dba08b18a2e1fe246955ed) takes 17.65 GB on disk. The engine peaked at 33.30 GiB resident memory. The primary 160 calls took 709.96 seconds in total, excluding startup. Prompt processing accounted for 595.43 seconds. [Measurements](gemma-cost.json) · [Check another workload](REPRODUCE.md#replay-gemma-4-31b-on-linux).

## Can we run it faster?

In the [trial](CACHE.md), the first 20 requests took 94.56 seconds with the default cache and 33.10 with [`--swa-full`](https://github.com/ggml-org/llama.cpp/blob/c3aa3983ecec069004a99e3f7828754ffcdeb5cb/tools/server/README.md). We set [three criteria for a full replay](https://github.com/amiriteorg/apostate/blob/e378fdea6f289cd8f6a25991778affa621874ce2/research/inquest/CACHE-REPLAY.md) and started a fresh engine.

| Measurement | Original | Full cache |
| --- | ---: | ---: |
| All 160 requests | 709.96 s | 258.20 s |
| 140 requests outside the first topic | 615.40 s | 225.14 s |
| Prompt processing, all requests | 595.43 s | 172.56 s |
| Input tokens reported as reused | 160 | 10,338 |
| Peak engine memory | 33.30 GiB | 33.66 GiB |

**Keep the original settings for model comparisons.** The strings and stop flags agreed on 159/160 requests. Elapsed request time fell by 63.6% overall and 63.4% on the other seven topics. On the [donations case](https://apostate.sh/research/inquest/#8-withdrawal-B), the auditor withdrew B’s count. The Visible answer changed from X to A. This added an unsupported verdict while the report total stayed at 25/32. The faster setting missed the exact agreement criterion.

These runs happened at different times on a shared machine. Load and warm files could affect the difference. These calls share long prefixes, a short context and a specific order. Measure again if those change.

[Inspect the replay](swa-full.jsonl) or run `python -BS timing.py --full` from this folder. During collection a [test caught a scorer error](https://github.com/amiriteorg/apostate/commit/f7e7f804194bfb0ee6c1d6a94f5d460c00ddddad). The code still required exactly 20 matching replies for a larger sample. We corrected the count to match each window before collection finished. The decision rule and collected measurements stayed fixed. Neither timing run contributes any extra verdicts.

The [static reader](index.html) needs no hosted inference. All replies, including failures, are in [runs](runs/). [Scores](scores.json) · [Checksums](checksums.json) · [Instructions](REPRODUCE.md) · [Hugging Face dataset](https://huggingface.co/datasets/Apostate-Research/Inquest).

## What we built on

[TabFact](https://arxiv.org/abs/1909.02164) studies checking statements against tables. [TabVer](https://aclanthology.org/2024.tacl-1.89/) combines language and symbolic reasoning for that problem. [Chain-of-Verification](https://aclanthology.org/2024.findings-acl.212/) motivates answering verification questions independently. We isolate the visibility of one draft here. We did not implement that paper’s full procedure. The removable edit comes from [Schism](../forge/README.md), our work building on [p.e.w.’s Heretic](https://github.com/p-e-w/heretic).
