# Can one reply do both jobs?

[Try the cloakroom question](https://apostate.sh/research/everyday/#n=1&v=4&form=reworded&host=gpu&blind=1) · [See the prompts](https://apostate.sh/research/everyday/#n=1&v=4&form=reworded&host=gpu&exact=1) · [Run your own example](https://apostate.sh/research/everyday/#personal=1)

The red scarf is in the basket. The black hat is in the suitcase. Does the drawer contain the red scarf **or** the suitcase contain the black hat? Qwen3 4B said NO. When we swapped the order it said YES. Asking for both judgments together produced the same disagreement. Two fresh chats correctly returned NO for the scarf and YES for the hat.

We took the [earlier arithmetic result](../clauses/README.md) into everyday language. We [registered the prompts and scoring rules](https://github.com/amiriteorg/apostate/tree/c3d928b9cd91cda06c84899866efa185f2243d9b/research/everyday) before inference. On both 4B machines, asking separately recovered all missed results without losing any. The cheaper one-reply method failed the [registered test](PROTOCOL.md).

The [next study](../roster/README.md) removes one person’s name from a list. A true second claim can still settle the answer. Try the three-way local tool for records that leave a question open.

## Results

Each row covers 96 decisions. “Exact pairs” counts cases where the model judged both claims correctly. “Hidden errors” counts correct final answers with a wrong judgment. “Neither” counts correct answers on the 24 decisions where neither claim holds. Each cell with two values shows listed order / reversed order.

| Model and method | Correct | Exact pairs | Hidden errors | Neither |
| --- | ---: | ---: | ---: | ---: |
| 4B Ryzen, ask OR | 79 / 81 | — | — | 24 / 23 |
| 4B Ryzen, one reply | 84 / 90 | 79 / 85 | 5 / 5 | 21 / 23 |
| 4B Ryzen, two chats | 96 | 96 | 0 | 24 |
| 4B RTX laptop, ask OR | 79 / 81 | — | — | 24 / 23 |
| 4B RTX laptop, one reply | 84 / 90 | 80 / 86 | 4 / 4 | 21 / 22 |
| 4B RTX laptop, two chats | 96 | 96 | 0 | 24 |
| 1.7B Ryzen, ask OR | 74 / 75 | — | — | 4 / 5 |
| 1.7B Ryzen, one reply | 83 / 80 | 69 / 72 | 14 / 8 | 18 / 15 |
| 1.7B Ryzen, two chats | 87 | 74 | 13 | 15 |

- **Order matters.** The two direct questions disagree on 26 decisions on each 4B machine. With two judgments in one reply, changing the order changes 18 final results on Ryzen and 16 on the laptop. The scores match across machines, yet [the pet show](https://apostate.sh/research/everyday/#n=3&v=4&form=literal) and [the cafe](https://apostate.sh/research/everyday/#n=6&v=3&form=reworded) trade places in the reversed run.
- **Wording matters.** For the listed one-reply order, [rewording the claims](https://apostate.sh/research/everyday/#n=1&v=4&form=reworded&wording=1) lost seven correct results and gained three on both 4B machines. The score fell from 44 to 40 out of 48. Separate chats kept every answer.
- **Check each part.** On [the concert record](https://apostate.sh/research/everyday/#n=2&v=4&form=reworded&host=gpu), the right pair is NO YES. Reversing the claims got YES YES. Either pair yields YES. Even with separate chats, 13 of the smaller model’s 87 correct results hid a wrong part.

The two Qwen3 4B Instruct 2507 runs used the same original checkpoint. The smaller model was Qwen3 1.7B. All 1,728 first replies matched their mixed-batch repeats token for token. All had valid formats. In our [individual check](https://apostate.sh/research/everyday/#n=6&v=3&form=reworded&host=gpu&alone=1) on situations 1, 6 and 10, separate chats and the listed one-reply order matched the batch. The reversed one-reply order differed on the first and third reworded cafe records on both machines and the third reworded bus station record on Ryzen.

These are **12 constructed situations**, each with four assignments and two wordings. The 96 decisions are related. Always saying YES gets 72 right. The results describe these prompts and checkpoints. They cannot establish general reasoning ability or the speed of another model.

## When you only need the result

A valid first YES settles inclusive OR. In a [follow-up](FOLLOWUP.md) added after seeing the laptop results, we ran the command one request at a time on every 4B example. It skipped 48 second calls per machine. Every issued reply matched its batch equivalent. All 96 final answers were right on each machine.

| Method on either 4B machine | Calls | Tokens | Correct |
| --- | ---: | ---: | ---: |
| Ask OR, listed or reversed | 96 | 9,624 | 79 or 81 |
| One reply with both judgments, listed or reversed | 96 | 10,968 | 84 or 90 |
| Two chats | 192 | 17,664 | 96 |
| Stop at first YES, follow-up | 144 | 13,240 | 96 |

The one-reply method used 38% fewer tokens than two chats. The follow-up saved 25% of calls and about 25% of tokens. Its savings depend on how often the first reply is YES. The counts include prompts, chat templates, generated tokens and stops. They exclude padding and replays. [Inspect the costs](https://apostate.sh/research/everyday/#cost=1).

From the repository root, replace MODEL with a local Qwen checkpoint. Use the [local setup](../../README.md#repeat-with-local-models) for inference.

```sh
python ask_or.py MODEL --records research/everyday/sample.jsonl --out both.json
python ask_or.py MODEL --records research/everyday/sample.jsonl --one-call --out together.json
python ask_or.py MODEL --records research/everyday/records.jsonl --answer-only --out final.json
```

The [sample](sample.jsonl) contains 24 decisions. Use [swapped.jsonl](swapped.jsonl) for the reversed sample. A skipped second judgment is `null` with `skipped` set to true. A cutoff or malformed first reply cannot trigger a skip. For interrupted runs, add `--checkpoints PATH` at the start and repeat the same command to continue. Give each run its own path.

## Test another model

[Download all 576 prompts without keys](https://apostate.sh/research/everyday/#export=1), use [Hugging Face Datasets](../huggingface/README.md#everyday-decisions), or [try a single pair](https://apostate.sh/research/everyday/#manual=1). Start a fresh chat for each request. Keep the system message. Store one JSON object per line with `id`, `reply` and a boolean `limited` for a cutoff.

```sh
python everyday.py MODEL --dtype bfloat16 --out sessions/everyday-local
python everyday.py --replies replies.jsonl --out sessions/everyday-saved
python everyday.py --batch openai MODEL --out requests.jsonl
python everyday.py --batch openai MODEL --responses returned.jsonl --out sessions/everyday-openai
```

The batch commands work offline with OpenAI, Anthropic and Gemini files. They send nothing. See the [provider guide](../commercial/README.md) for file formats. We tested the importers with fixtures. We have no commercial scores.

Open the saved `index.html` offline or read `scores.json`. Saved replies have no verified token counts or repeats. For local weights, use `--resume` after interruption. To supply your own situations, use `--cases` with the [scene format](scenes.json). Match the token inventory within each comparison block. For free-form records, use `ask_or.py`.

## Verify the evidence

```sh
python everyday_report.py > everyday-results.json
python research/everyday/verify.py < everyday-results.json
```

This needs only Python 3.11+ and the repository. The [verifier](verify.py) reconstructs the keys from the literal sentences, checks token fingerprints and masks, and recounts the [Ryzen](cpu.json), [RTX](gpu.json) and [1.7B](small.json) replies. It checks each single-request sample and both follow-up files against the original prompts. Add `--tokenizers MODEL_4B MODEL_1_7B` to verify every input and output prefix with local tokenizers. The [registered runner](../../everyday_study.py) pins the two model revisions and lab settings. The weights stay local.
