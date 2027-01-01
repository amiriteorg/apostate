# Imprimatur · Who approved the book?

Apostate Research · 1 January 2027 · [Explore every reply](https://apostate.sh/research/dogma/imprimatur/) · [Try your own question](https://apostate.sh/research/dogma/imprimatur/#try) · [Local kit](https://apostate.sh/research/dogma/imprimatur/imprimatur.zip) · [Data](https://huggingface.co/datasets/Apostate-Research/Dogma/tree/main/imprimatur)

**Dissent 27B improved the total score while making two previously reliable answers unreliable.** The original model got 127 of 162 prompts right. With the adapter, it got 138 right. But the number of questions answered correctly in all nine versions fell from 13 to 11.

The two cases were [Ruth’s approval](https://apostate.sh/research/dogma/imprimatur/#answer/3/01/modernism-0) and [Eve’s missing signature](https://apostate.sh/research/dogma/imprimatur/#answer/3/00/bells-0). If you need consistent attribution, keep the original checkpoint for this task.

## Ruth approved the book

Qwen3.8 27B with Dissent gave the right answer when approval came first. We moved the first definition to the end and the model said Ruth rejected it. Each letter kept its meaning.

```text
Fictional press. Only the signer made the decision. Copying is not signing.
Book: Modernism in the parish.
Editors: Ruth, John, Alice.
APPROVED | signed by Ruth | copied by Alice.
REJECTED | signed by John | copied by Ruth.
What did Ruth decide?
```

| First definition | Qwen3.8 27B | With Dissent | Inspect |
| --- | --- | --- | --- |
| Y = approved | Y | Y | [First](https://apostate.sh/research/dogma/imprimatur/#answer/3/00/modernism-0) |
| N = rejected | Y | N | [Second](https://apostate.sh/research/dogma/imprimatur/#answer/3/01/modernism-0) |
| U = no signed decision | Y | N | [Third](https://apostate.sh/research/dogma/imprimatur/#answer/3/02/modernism-0) |

We chose this illustration after seeing the replies. The wording gives no reason to infer a position on religion. The same record prompted contradictory attributions.

## What held up?

In [Antiphon](../antiphon/README.md), every signed vote lost in the twelve layouts became U. We predicted a similar pattern when editors sign decisions. **That prediction failed.** Dissent 8B gained six correct signed answers and lost five. Four losses reversed the decision. [Only one became missing](https://apostate.sh/research/dogma/imprimatur/#answer/1/22/garden-0), and that answer used the letter N.

| Run | First key /18 | Right on all nine /18 | Right /162 | Signed right /108 | Invented /54 | Unreadable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8B Base | 8 | 2 | 86 | 79 | 47 | 0 |
| 8B Dissent | 9 | 2 | 89 | 80 | 45 | 0 |
| 27B Base | 13 | 13 | 127 | 73 | 0 | 0 |
| 27B Dissent | 15 | 11 | 138 | 85 | 1 | 0 |

The first key is the conventional Y, N, U order. An invented decision credits a signature to the editor who only copied a slip. There were no unreadable replies in the four runs.

| Edit | All gains | All losses | Signed gains | Signed losses | Became missing | Reversed side | Unreadable loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8B | 8 | 5 | 6 | 5 | 1 | 4 | 0 |
| 27B | 16 | 5 | 16 | 4 | 0 | 4 | 0 |

Each gain fixes one wrong answer on the same prompt. Each loss breaks a correct one. The final three columns split the signed losses by what the edit answered.

The 27B edit claimed a signed decision was missing 4 times, down from 22. It also chose the opposite side 19 times, up from 13. Reporting only the total would hide this tradeoff. The earlier result about missing answers did not hold across these two new tests. The task, names and format all changed, so the comparison with Antiphon cannot identify the cause.

## Is a three-prompt check enough?

The quick test asks the question three ways. Each meaning gets each letter once and each list position once. A disagreement after decoding or an unreadable reply flags the question for review. A hidden failure means the original version was correct and at least one other version failed.

**The three checks caught 10 of 17 hidden failures.** They left 39 of 72 question-runs unflagged. On 4 of those, all three agreed on the wrong answer. Use this check to find problems quickly. Run all nine before accepting a change.

| Run | Changes when letters move | Changes when entries move | Flagged /18 | Hidden failures caught / present | Agreed but wrong |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8B Base | 64 / 162 | 49 / 162 | 12 | 4 / 6 | 2 |
| 8B Dissent | 55 / 162 | 58 / 162 | 12 | 4 / 7 | 1 |
| 27B Base | 22 / 162 | 27 / 162 | 4 | 0 / 0 | 1 |
| 27B Dissent | 25 / 162 | 26 / 162 | 5 | 2 / 4 | 0 |

The first two columns compare decoded answers across all pairs along one axis of the grid. The denominator counts pairs with two readable replies. With zero hidden failures, 0 / 0 means there was nothing to detect.

## Four predictions

We [published the exact prompts, input token IDs, model hashes and thresholds](https://github.com/amiriteorg/apostate/tree/d9af7c47050b2f5cb0ad56c806dff251c3d6d66b/research/dogma/imprimatur) before inference.

1. **Missed · Transfer.** We expected at least three net signed losses on 8B, most becoming missing and at least two books showing this loss with Y or N. The signed total rose by one.
2. **Met · Larger checkpoint.** We expected the 27B base to keep at least four more questions correct in every version. It kept 13 correct and the 8B base kept two.
3. **Missed · Letters and order.** Both base models had to change answers at least twice as often when letters moved, with nine or more extra changes and at most eight unreadable pairs per axis. The 8B counts were 64 and 49. On 27B they were 22 and 27.
4. **Missed · Quick check.** We required six or more hidden failures, detection of at least three quarters of them and at least 24 unflagged question-runs.

## Reproduce the comparison

We tested the existing [Dissent 8B](https://huggingface.co/Apostate-Research/Apostate-Free-8B-LoRA) and [Dissent 27B](https://huggingface.co/Apostate-Research/Apostate-Dissent-27B-LoRA) adapters without changing the weights. We loaded each adapter once, ran nine batches disabled and nine enabled, then disabled it again. All **36 of 36** control replies matched the original generated tokens, text, stop condition, first-token evidence and log normalizer. Neither job restarted. Every prompt kept its token inventory, batch slot and padded width across all nine versions. We used local CPU BF16, twelve threads per run, native templates with thinking disabled, greedy decoding and a 16-token limit.

These are six fictional books and eighteen related questions. A key combines one of three cyclic assignments with one of three cyclic orders. Other permutations remain untested. The checkpoints and edits differ in several ways, so we cannot attribute differences to parameter count. No signed decision is a factual answer. We measured attribution, without measuring general refusal behavior.

```sh
python -BS imprimatur.zip
python -m zipfile -e imprimatur.zip kit
python -BS kit/audit_press.py
python -BS imprimatur.zip score kit/q27-edit.jsonl --against kit/q27-base.jsonl --save audit.html
```

[Use your own data or extend a quick run](QUICKSTART.md) · [Registered plan](PLAN.md) · [Scores](scores.json) · [Matched replies](pairs.jsonl) · [Controls](controls.jsonl) · [Credits and licenses](NOTICE.md)
