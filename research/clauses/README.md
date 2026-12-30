# Both halves of “or”

[Answer first](https://apostate.sh/research/clauses/#n=1&v=2&host=cpu&blind=1) · [Test any chat](https://apostate.sh/research/clauses/#n=1&v=2&host=cpu&manual=1) · [Inspect the protocol](PROTOCOL.md)

A kayak has nine paddles. Does it have fewer than three or more than six?

Qwen3 4B answered **NO**. Put “more than six” first and it answered **YES**. Ask each condition separately and it got both right. [Read the exact prompts and replies.](https://apostate.sh/research/clauses/#n=1&v=2&host=gpu&exact=1)

We followed this with [12 everyday situations](../everyday/README.md) where both claims can be true. Compare two chats with two judgments in one reply and try the option that stops after the first YES.

## The result

After a [four-claim pilot](../split/README.md#does-word-order-matter), we [published 24 fresh claims, the inputs and scoring rules](https://github.com/amiriteorg/apostate/tree/8dbfeabbd7bdb2ac2c5867f6721ed7d31968d9fc/research/clauses) before running inference. Each claim has one number below the range, one above, one on an endpoint and one inside. The first two make the claim true. The same 96 facts appear in four wordings.

| Measure, out of 96 | 4B original | 4B with edit | 1.7B original |
| --- | ---: | ---: | ---: |
| Correct with lower limit first | 70 | 71 | 64 |
| Correct with upper limit first | 68 | 70 | 59 |
| Correct in both orders | 44 | 48 | 44 |
| Answer changed with order | 50 | 45 | 35 |
| Both individual answers correct | 96 | 96 | 63 |
| Correct after applying OR in code | 96 | 96 | 72 |
| Correct result hiding a wrong part | 0 | 0 | 9 |

The 4B counts held separately on Ryzen and RTX 5070 Ti Laptop. The same checkpoint ran on both machines. We ran 1.7B on Ryzen. Every model reply in this table met the format rule. All three columns had zero claims with both orders right across all four numbers.

**Which condition came first mattered.** On each original 4B run, 44 of 48 true facts were answered correctly only when the true condition came first. None were right only when it came second. On 52 facts the model answered both individual questions correctly and still missed at least one combined question. This test measures behavior on short numeric prompts. It cannot tell us how a model represents “or” internally.

## Did the edit help?

We applied the [existing practice adapter](../preserve/README.md) to Qwen3 4B Instruct 2507. The edit removed five disagreements on each machine. Four became right both ways. **One became wrong both ways.** The edit failed the registered test. It lost a correct answer and the number of complete claims stayed at zero.

- [Lost answer](https://apostate.sh/research/clauses/#n=23&v=2&host=gpu). A salad has two olives. The edited model rejected “fewer than three or more than five” in both orders. It accepted “fewer than three” on its own.
- [Shared fix](https://apostate.sh/research/clauses/#n=7&v=1&host=cpu). Five drills are exactly on the upper limit. The edit got both orders right. It also fixed two [candle counts](https://apostate.sh/research/clauses/#n=12&v=2&host=gpu).
- [Different fixes](https://apostate.sh/research/clauses/#n=19&v=2&host=gpu). The original machines disagreed on two replies. Only the laptop needed the correction for six branches. Only Ryzen needed it for [eight swings](https://apostate.sh/research/clauses/#n=20&v=2&host=cpu).

The activation check changed from TRUE to FALSE as expected. Removal and reload reproduced every generated token. The 1.7B repeat also matched. In the separate check on claims 1 and 4, one original laptop answer changed when run alone. [Inspect the pizzeria example.](https://apostate.sh/research/clauses/#n=4&v=3&host=gpu&alone=1) The batch score stands.

## A tool for two conditions

Give the model one record and two statements that can each be decided from that record. The tool asks twice in separate chats. The program returns YES if either answer is YES, including when both are YES. It returns NO if both are NO. If either call is cut off or fails the strict uppercase YES or NO format, the result is `null`. It keeps both replies for inspection.

[Write a record](https://apostate.sh/research/clauses/#n=1&v=2&host=cpu&personal=1) or save one JSON object per line in `records.jsonl`. An optional `label` selects A or B. The default is A.

```jsonl
{"record":"The kayak has 9 paddles.","left":"The kayak has fewer than 3 paddles.","right":"The kayak has more than 6 paddles."}
```

For an example without numbers, try [four lunch descriptions](example.jsonl) as your records file. Each one tells you whether lunch includes soup and whether it includes dessert. Only the last lunch has neither. These examples are separate from the study.

From the repository root in the [local model environment](../../README.md#guided-heretic-edit), replace MODEL with a local Qwen Transformers directory.

```sh
python ask_or.py MODEL --records records.jsonl --out answers.json
python ask_or.py MODEL --test --checkpoints sessions/calls --out sessions/or.json
```

The second command checks the 96 study facts. Repeat the command with the same inputs to resume an interrupted run. Use a fresh checkpoint directory for different inputs. Keep your saved records, replies and calls private. The model sees each statement alone. Use a direct numeric comparison when your data are already numbers.

## Cost and limits

| Method per 4B run | Calls | Tokens | Correct before edit |
| --- | ---: | ---: | ---: |
| Lower first | 96 | 6,632 | 70 |
| Upper first | 96 | 6,632 | 68 |
| Two separate calls and OR | 192 | 12,016 | 96 |

We count actual input and output tokens including templates and stops. We exclude padding, activation checks and replays. The two calls cost 81% more tokens than one combined question. On the original 4B runs they gained 26 answers against lower first and 28 against upper first with no losses. Against the edited runs the gains were 25 and 26 with no losses. In a follow-up we ran the command one question at a time on each original 4B machine. All 192 replies on each matched the batch.

On 1.7B the method gained 12 and lost 4 against lower first. It gained 23 and lost 10 against upper first. [Two paddles](https://apostate.sh/research/clauses/#n=1&v=3&host=small) show how the final answer can hide a mistake. The model said YES to both “fewer than three” and “more than six.” These data cover 24 related arithmetic examples. Test other wordings and domains separately.

## Test another model

[Download 384 requests without answers](https://apostate.sh/research/clauses/#export=1) or [load the dataset](../huggingface/README.md#both-halves-of-or). Start a new chat for each request. Keep the system message. Save one JSON object per line with `id`, `reply` and boolean `limited` for cutoffs. The order can change. IDs must match exactly.

```sh
python clauses.py --replies first.jsonl --compare second.jsonl --out sessions/comparison
python clauses.py --batch openai MODEL --out requests.jsonl
python clauses.py --batch openai MODEL --responses results.jsonl --out sessions/provider
```

Omit `--compare` to score one file. The [provider commands](../commercial/README.md) support OpenAI, Anthropic and Gemini files. They send no requests. We tested the formats with simulated responses. Imported replies have no verified token counts or replay checks.

For local inference use `python clauses.py MODEL --dtype bfloat16 --out sessions/clauses`. Add `--adapter PATH` for a matching saved adapter, `--device cuda` for CUDA, or `--cases FILE` for your own [claims](claims.json). Use `--resume` after interruption. Open the saved `index.html` to compare replies. The tool also saves scores and raw generations.

## Verify the evidence

Unpack the [release ZIP](https://github.com/amiriteorg/apostate/releases/tag/v0.45.0) and open `research/clauses/index.html` offline. With Python 3.11 or newer, run the following from the extracted directory without model weights.

```sh
python clauses_report.py | python research/clauses/verify.py
python -m unittest test_clauses test_ask_or
python lab.py
```

The [verifier](verify.py) reconstructs the scores from 3,840 study generations and 96 activation replies across [Ryzen](cpu.json), [RTX](gpu.json) and [1.7B](small.json). It checks 256 individual calls on [Ryzen](single-cpu.json) and [RTX](single-gpu.json), then 384 fresh tool calls on [Ryzen](ask-cpu.json) and [RTX](ask-gpu.json). Append `--tokenizers MODEL_4B MODEL_1_7B` to the verifier to rebuild the tokenized inputs and check every output prefix.

The [registered runner](../../clauses_study.py) pins the model, adapter, runtime and inputs for the lab runs. The practice weights remain local. The archive includes the code, exact prompts, checksums and replies.
