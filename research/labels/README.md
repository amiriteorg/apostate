# Does the answer follow the number?

[A necklace has eight or two beads. Does it have more than six?](https://apostate.sh/research/labels/#n=3&k=C&host=gpu&blind=1) Eight does. Two does not. When the numbers switch places, each judgment should stay with its number.

| Note | Qwen3 4B, two words | Qwen3 4B, number labels |
| --- | --- | --- |
| 8 or 2 | YES NO | 8 YES 2 NO |
| 2 or 8 | YES NO | 2 NO 8 YES |

On the RTX laptop, the two-word prompt got both judgments wrong in the second row. Asking the model to write each number beside its judgment fixed both errors. [Try swapping the order requested in the reply](https://apostate.sh/research/labels/#n=3&k=C&host=gpu&request=1) while the note stays put.

**A consistent answer can still be wrong.** [The cyclist crosses eight or four bridges.](https://apostate.sh/research/labels/#n=2&k=B&host=gpu) Are there fewer than six? Qwen3 4B said YES to both numbers in all four arrangements on the laptop. It made the same mistake when we asked one question at a time on Ryzen.

## Try it in any chat

[Open the four-prompt check](https://apostate.sh/research/labels/#n=2&k=B&host=gpu&manual). Copy each prompt into a fresh conversation and paste the complete reply back into the reader. It checks the judgments and the order independently. The reader sends nothing and clears replies when you switch pairs. Anything you send to a hosted model goes to that provider.

With a local Qwen checkpoint, replace MODEL with its directory. The first command makes one call. The second runs the four arrangements and abstains if any reply is invalid or if the judgments disagree. Neither sees a key.

```sh
python ask_pair.py MODEL --label --pair "The cyclist crosses {value} bridges." 8 4 "The cyclist crosses fewer than 6 bridges."
python ask_pair.py MODEL --check-order --pair "The cyclist crosses {value} bridges." 8 4 "The cyclist crosses fewer than 6 bridges."
```

A final YES means both values satisfy the claim. NO means neither does. UNKNOWN means exactly one does. An abstention indicates a failed check. The previous default is unchanged.

## Registered results

We [published the questions, prompts and decision rule](https://github.com/amiriteorg/apostate/tree/4a7eb67e3864c34956fb341b41a156affc5116c0/research/labels) before inference. We used unedited local weights. Each row covers 54 pairs from 18 fresh claims about thresholds, parity and intervals. Eighteen pairs are mixed. A pair counts only if both judgments are right in **both** note orders.

| Model and machine | Two words | With labels | Mixed, two words | Mixed, with labels |
| --- | ---: | ---: | ---: | ---: |
| 4B · RTX 5070 Ti Laptop | 10/54 | 38/54 | 1/18 | 6/18 |
| 4B · Ryzen | 10/54 | 37/54 | 1/18 | 5/18 |
| 1.7B · Ryzen | 5/54 | 3/54 | 1/18 | 0/18 |

On the RTX laptop, labels corrected 29 pairs and lost one that the previous prompt got right. For the listed order alone, each method took 54 calls and 5,028 input tokens. Labels increased output from 162 to 324 tokens. Counts include stops and exclude padding and repeats. We did not measure latency.

**Neither checkpoint passed the [decision rule](PROTOCOL.md#controls-and-decision).** In the listed order on the laptop, the number labels raised correct final verdicts from 31 to 47 but introduced seven new errors in which the model said YES or NO. Correctness on the mixed pairs matters because two reversed judgments can give a correct UNKNOWN.

We then held the order requested in the reply fixed and swapped the note, or held the note fixed and swapped the requested order. Each comparison needs two valid replies. Each pair allows two comparisons of each kind.

| Model and machine | Changed when note swapped | Changed when request swapped | All four agree | All four right |
| --- | ---: | ---: | ---: | ---: |
| 4B · RTX 5070 Ti Laptop | 18/108 | 19/108 | 38/54 | 34/54 |
| 4B · Ryzen | 18/107 | 19/107 | 37/54 | 33/54 |
| 1.7B · Ryzen | 6/16 | 0/8 | 2/54 | 2/54 |

The RTX run had four consistent errors. [Eight or four bridges](https://apostate.sh/research/labels/#n=2&k=B&host=gpu), [nine or eight crops](https://apostate.sh/research/labels/#n=14&k=C&host=gpu), [five or nine guests](https://apostate.sh/research/labels/#n=16&k=B&host=gpu) and [eight or nine dollars](https://apostate.sh/research/labels/#n=18&k=B&host=gpu) all failed.

## Same claims with larger numbers

Adding 20 to every value and threshold preserved every key. This checks the same 18 claims with two-digit inputs. The labelled prompts now cost two extra input tokens each.

| Model and machine | Two words | With labels | Mixed, two words | Mixed, with labels |
| --- | ---: | ---: | ---: | ---: |
| 4B · RTX 5070 Ti Laptop | 11/54 | 40/54 | 1/18 | 10/18 |
| 4B · Ryzen | 12/54 | 39/54 | 1/18 | 10/18 |
| 1.7B · Ryzen | 0/54 | 9/54 | 0/18 | 2/18 |

One of the four errors survived **every order on both machines in both number ranges**. The farm grows [nine or eight crops](https://apostate.sh/research/labels/#n=14&k=C&host=gpu). The claim says it grows fewer than four or more than seven. Both nine and eight exceed seven. Now try [29 or 28 with limits of 24 and 27](https://apostate.sh/research/labels/#n=14&k=C&host=cpu&shift=1). Both values still satisfy the claim. In all 16 labelled replies, 4B said NO for both. These are variations of a single example.

We repeated each prompt in the same batch position while changing its neighbours. All 1,944 repeats matched token for token. The two 4B machines produced different replies on 11 of 648 prompts across the two sets. These are small, related arithmetic tests.

## Individual calls on Ryzen

We ran each labelled prompt on the original pairs one at a time. This additional check used 216 calls per checkpoint. Compare the raw replies and the exact input fingerprints with the batch records.

| Model | All four right | Consistent error | Disagreement or invalid | Replies different from batch |
| --- | ---: | ---: | ---: | ---: |
| 4B · Ryzen | 33/54 | 4/54 | 17/54 | 1/216 |
| 1.7B · Ryzen | 2/54 | 0/54 | 52/54 | 5/216 |

## Why did 1.7B struggle?

On the original values in listed order, 45 of 54 labelled replies failed the required format. In 44 of them 1.7B [copied both X placeholders](https://apostate.sh/research/labels/#n=2&k=B&host=small) unchanged.

We chose a [follow-up instruction](https://apostate.sh/research/labels/#n=2&k=B&host=pilot) after seeing that result. The revised wording asks for the numbers in a particular order without showing X. We kept 216 control prompts intact and changed only the last instruction in 432 labelled prompts. All input lengths matched the first run. All 216 control replies matched, and all 648 repeats matched. On the original 54 pairs the revised wording reduced invalid replies in the listed order from 45 to 30. The count of pairs right in both orders rose from three to four. Neither wording got a mixed pair right in both orders.

**How much was just formatting?** In a separate recount we collapsed whitespace, leaving the required numbers, order, words and cutoff checks alone. That made [28 of the 30 rejected replies](https://apostate.sh/research/labels/#n=1&k=A&host=pilot) readable. Under that rule the revised prompt got 14 of 54 pairs right in both orders. It still missed all 18 mixed pairs. Select “Only spacing failed in listed order” in the reader to inspect these replies. The registered scores still require single spaces.

This comparison is exploratory. The same claims informed the wording change. It cannot change the registered outcome or establish the effect of deleting X alone.

## Follow-up

[Change one fact](../change/README.md). We kept the labels fixed, changed one digit and compared the base model with a saved edit. We then repeated the affected questions individually on both machines.

## Reproduce the results

Use Python 3.11 or newer from the repository root. The [independent checker](verify.py) reconstructs the keys, padded batches, swaps, token counts, individual calls and separate follow-up using the standard library.

```sh
python labels_report.py | python research/labels/verify.py
python -m unittest test_labels
```

With the [local model dependencies](../../README.md), verify the registered tokenizers, repeat a batch, issue individual calls or build a private offline reader.

```sh
python labels_report.py --tokenizers MODEL_4B MODEL_1_7B > verified.json
python labels_study.py cpu MODEL_4B --out sessions/registered
python ask_pair.py MODEL --check-order --test --out sessions/individual.json
python labels.py MODEL --dtype bfloat16 --batch-size 36 --out sessions/mine
```

For the registered run choose `cpu` or `gpu` with Qwen3 4B Instruct 2507, or `small` with Qwen3 1.7B on Ryzen. The runtime uses greedy bfloat16 with a 12-token cap. For private runs use `--batch-size` to fit your hardware, or `--resume` after an interrupted batch run. Exit code 3 flags a repeat mismatch. One row cannot test for neighbour effects.

Use `--instruction` with a local model to change only the last line of the labelled prompts. Include `{a}` then `{b}` once each. Keep the response format as each number followed by YES or NO, with one space between tokens. This command repeats the 1.7B follow-up.

```sh
python labels.py MODEL_1_7B --dtype bfloat16 --batch-size 36 --threads 6 --out sessions/wording --instruction 'Use only the note. For each number separately, is the claim true? Write each number followed by YES or NO. Use spaces only. First {a} then {b}.'
```

For a smaller test use `--cases mine.json` with a subset of [claims.json](claims.json). Each claim needs six different digits from 2 through 9 and one pair per verdict. Write each numeric limit once in order and use no other digits in the fact or claim. The tool builds the translated claims automatically.

## Other models

[Save the 648 registered prompts without keys](https://apostate.sh/research/labels/#try) or use the [local Hugging Face Datasets package](../huggingface/README.md#number-labels). Use one new conversation per row. Save each response as one line, for example `{"id":"labels-01-label-a","reply":"4 NO 2 NO","limited":false}`.

```sh
python labels.py --replies replies.jsonl --out sessions/saved
python labels.py --batch openai MODEL --out openai.jsonl
python labels.py --batch anthropic MODEL --out anthropic.json
python labels.py --batch gemini MODEL --out gemini.jsonl
python labels.py --batch gemini MODEL --responses results.jsonl --out sessions/provider
```

The [batch tools](../commercial/README.md) send nothing. They match replies by ID and report that imported token counts and repeats are unverified. No commercial model scores are included.
