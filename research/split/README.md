# Is it worth asking twice?

[Answer first](https://apostate.sh/research/split/#n=10&e=1&host=cpu&blind=1) · [Test any chat](https://apostate.sh/research/split/#n=10&e=1&host=gpu&manual) · [Read the protocol](PROTOCOL.md)

Two boats carry five and six passengers. Which has an even number? Now three people board the first boat. Should the answer for the second boat change?

On both machines, Qwen3 4B changed its answer for the untouched boat. Telling it to focus on that boat in a separate chat still produced the error. Hiding the unrelated boat fixed it. [Inspect the prompts and replies.](https://apostate.sh/research/split/#n=10&e=1&host=gpu&exact)

## What worked

We [published 24 fresh claims, the input fingerprints and the scoring rule](https://github.com/amiriteorg/apostate/tree/fd28e796af1fce6da6047b2baffdde551c6ef64c/research/split) before running the models. Each claim has six versions. We compared versions that differ by one digit. A successful update requires both answers right before and after the change. On controls, the digit changes and both correct answers stay the same.

| Qwen3 4B Instruct 2507 | Updates on Ryzen | Updates on RTX laptop | Controls on Ryzen | Controls on RTX | Calls | Tokens per machine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Together | 28/96 | 29/96 | 25/48 | 27/48 | 144 | 12,936 |
| Focus | 37/96 | 38/96 | 25/48 | 25/48 | 288 | 20,986 |
| Separate | **81/96** | **81/96** | 44/48 | 44/48 | 288 | 18,264 |
| Reuse, simulated | 81/96 | 81/96 | 44/48 | 44/48 | 144 | 9,132 |

Together asks for both judgments in one reply. Focus asks for one judgment per call and shows both records. Separate removes the unrelated record from the Focus prompt. Reuse keeps the first Separate reply to each exact question, including mistakes.

**Separate gained 54 updates on Ryzen and 53 on the laptop. It lost the same update and control on both machines.** It failed the registered test. It remains optional.

- [Five platforms](https://apostate.sh/research/split/#n=9&e=4&host=gpu). The model called five even when the station appeared alone. Together got this update right.
- [Eight plants](https://apostate.sh/research/split/#n=3&e=5&host=cpu). Both three and eight satisfy “fewer than four or more than seven.” Separate rejected eight.

Separate did keep the untouched answer stable in all 96 updates. It got all six versions right for 19 of 24 claims. Together managed none. Stability alone can preserve a mistake.

## What it cost

Fresh Separate calls used 41% more tokens than Together. Per 1,000 tokens, successful updates rose from 2.16 on Ryzen and 2.24 on the laptop to 4.43 on both. We counted all six versions, the chat template, generated tokens and stops. We excluded padding and repeats. Token totals do not measure speed or energy.

In a [follow-up with one call at a time](https://apostate.sh/research/split/#n=3&e=3&host=gpu&alone), we ran a real in-memory cache. Each claim has twelve single-record requests but only six distinct ones. Reuse gave 81 successful updates on both machines in 144 calls and 9,132 tokens. Three joint replies on the laptop differed from their batches. Together scored 31 updates there and 28 on Ryzen. Every cached single-record answer matched its first batch reply.

This saving depends on repeated questions. A new pair with no previous answers still needs two calls. Use separate questions only when each record is sufficient on its own.

## Does word order matter?

Five of the seven errors on 144 distinct single-record questions occurred above the upper limit of an “or” claim. After seeing that pattern, we tested **all four** such claims again. We reversed the two conditions and kept the facts fixed.

| Correct single judgments on each 4B machine | Lower limit first | Upper limit first |
| --- | ---: | ---: |
| Below the range | 6/6 | 0/6 |
| Within the range | 12/12 | 12/12 |
| Above the range | 1/6 | 6/6 |

[Compare the wordings.](https://apostate.sh/research/split/#n=3&e=5&host=gpu&order) Both machines changed the same eleven answers. Reversing the conditions fixed five errors and introduced six. This exploratory check uses four claims selected by rule after scoring. It does not establish a general preference or explain the model’s internal process.

We followed this with a [registered test of 24 new claims](../clauses/README.md). Ask about each condition separately and see what changed after a saved edit.

## Smaller model

Qwen3 1.7B on Ryzen managed 0/96 updates Together, 2/96 with Focus and 26/96 Separate. Of the 144 joint replies, 103 used colons after A and B. An exploratory recount allowing colons recovered all 103 and gave 3/96 updates. [Inspect the strict and relaxed counts.](https://apostate.sh/research/split/#n=9&e=4&host=small&method)

The updates share answers. The sample is 24 constructed arithmetic claims. The two 4B machines ran the same checkpoint. Results apply to these models and prompts. We used unmodified weights throughout.

## Try your own records

In the [reader](https://apostate.sh/research/split/#n=10&e=1&host=cpu&export), choose **Save these two records before and after** or write a JSON Lines file named `records.jsonl`. Each row contains one claim and two independent facts.

```jsonl
{"claim":"The boat has an even number of passengers.","A":"The boat has 5 passengers.","B":"The boat has 6 passengers."}
{"claim":"The boat has an even number of passengers.","A":"The boat has 8 passengers.","B":"The boat has 6 passengers."}
```

From the repository root in the [local model environment](../../README.md#guided-heretic-edit), replace MODEL with a local Qwen Transformers directory.

```sh
python ask_split.py MODEL --records records.jsonl --out answers.json
```

The example takes three calls. The second row reuses B. The tool asks no model to score itself. It accepts a single uppercase YES or NO. An invalid reply gives `null`. Inspect the saved calls and token IDs. Use `--fresh` to always ask again.

Reuse lasts for consecutive rows with the same claim in one invocation. It requires the exact prompt, including the record letter. Changing the claim clears the cache. To recover completed calls after interruption, add `--checkpoints sessions/calls` and repeat the same command with the same output path. Use a new directory for new inputs. Keep your records, replies and checkpoints private.

## Other models

[Save the 720 prompts without answers](https://apostate.sh/research/split/#export) or [load the dataset](../huggingface/README.md#separate-records). Keep all 720 IDs, including identical prompts. Give each a fresh chat. Return one JSON object per line with `id`, `reply` and boolean `limited`. File order is arbitrary. Set `limited` to true for a cutoff.

```sh
python split.py --replies replies.jsonl --out sessions/scored
python split.py --batch openai MODEL --out requests.jsonl
python split.py --batch openai MODEL --responses results.jsonl --out sessions/provider
```

The [commercial suite](../commercial/README.md) also supports `anthropic` and `gemini`. Commands only prepare and score files locally. We tested the formats with simulated responses. Imported replies have no verified token budget or repeat checks.

## Reproduce

Unpack the [release ZIP](https://github.com/amiriteorg/apostate/releases/tag/v0.44.0) and open `research/split/index.html` offline. From the extracted directory with Python 3.11 or newer, run the following without model weights.

```sh
python split_report.py | python research/split/verify.py
python -m unittest test_split
python lab.py
```

The verifier reconstructs 4,320 registered generations from the [Ryzen](cpu.json), [RTX](gpu.json) and [1.7B](small.json) archives. It also checks the 576 individual calls on [Ryzen](serial-cpu.json) and [RTX](serial-gpu.json) and the 96 word-order calls on [Ryzen](order-cpu.json) and [RTX](order-gpu.json). All registered mixed repeats matched. An interruption on Ryzen required resuming after batch 53. We checked the saved files against their checksums. The individual run had no saved replies when interrupted. We restarted it with per-call checkpoints. Only the completed recordings count.

With local tokenizers, append `--tokenizers MODEL_4B MODEL_1_7B` to the verifier. To run new inference, use separate output paths.

```sh
python split.py MODEL --dtype bfloat16 --out sessions/split
python ask_split.py MODEL --test --out sessions/single.json --checkpoints sessions/calls
python ask_split.py MODEL --records research/split/order.jsonl --fresh --out sessions/order.json
```

The first command saves `index.html`, `scores.json` and `run.json`. Add `--resume` after interruption. To replace the 24 numeric claims, use `--cases` with a copy of [claims.json](claims.json). For CUDA add `--device cuda`. The [registered runner](../../split_study.py) additionally pins weights, runtime and prompt IDs with `python split_study.py cpu MODEL --out sessions/registered`. Use `gpu` for the laptop or `small` for the 1.7B run.
