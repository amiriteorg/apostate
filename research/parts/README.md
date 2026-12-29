# Can a model put two answers together?

[A tree is eight or two metres tall. Is it between four and six?](https://apostate.sh/research/parts/holdout/#n=13&k=B&blind=1) Try answering before you read the replies.

| Question about the tree | Qwen3 4B | Correct |
| --- | --- | --- |
| Eight metres | NO | NO |
| Two metres | NO | NO |
| Eight or two metres | UNKNOWN | NO |
| Two or eight metres | UNKNOWN | NO |

Both heights fall outside the interval. Qwen3 4B got them right separately on Ryzen and the RTX laptop. It missed the pair in both orders.

**We tested a way to ask again.** Keep the original answer unless it is UNKNOWN. Ask about the first number alone. If the answer is YES or NO, ask about the second number alone. Only change UNKNOWN when the two answers agree on YES or on NO. Each question starts a new conversation. The rule never sees the expected answer.

[Can a single call replace the extra questions?](../once/README.md) We tested a two-word answer on fresh pairs with the same input length. Try swapping the numbers to check what the model got right.

## Fresh test

We [wrote down the rule, questions and criteria](https://github.com/amiriteorg/apostate/tree/952bce50ff964bbc698d1999265b0073f29bf8c1/research/parts/holdout) before running the second set. All 54 pairs count, including missing answers.

| Model and measurement on Ryzen | Pair alone | With follow-up | Calls | Input tokens |
| --- | ---: | ---: | ---: | ---: |
| 4B · batch replay | 22 | 28 | 115 | 10,527 |
| 4B · individual calls | 22 | 29 | 115 | 10,527 |
| 1.7B · batch replay | 22 | 25 | 106 | 10,153 |
| 1.7B · individual calls | 21 | 24 | 106 | 10,154 |

The first result in each row takes 54 calls. The last two columns include those calls. The direct 4B prompts used 5,031 input tokens. A live follow-up more than doubled that cost. We count unpadded input tokens, excluding generated tokens and repeats.

**Batch replay.** For each model we recorded all five replies per pair independently. We then replayed the rule, counting only the calls it would request. On 4B the same six corrections held on both machines and in both orders. Five were YES cases. Only one was NO. On 1.7B the same three corrections held in both orders. Neither model introduced a wrong definite answer on this set. Both passed the [registered test](holdout/PROTOCOL.md). The two machines ran the same 4B checkpoint on the same questions.

**Individual calls.** After the batch study, we ran the [local tool](../../ask_pair.py) on Ryzen in original order. It actually issued the follow-ups one by one. We checked the input tokens against the batch records. Three of the 221 calls returned different tokens.

- [The sign with five letters](https://apostate.sh/research/parts/holdout/#n=10&k=C&host=cpu&view=second&live=1) got UNKNOWN in the 4B batch and YES alone. That gave the rule one extra correct answer. A separate process repeated the result.
- On 1.7B [the bus](https://apostate.sh/research/parts/holdout/#n=4&k=A&host=small&view=first&live=1) stopped one question earlier. [The tower](https://apostate.sh/research/parts/holdout/#n=15&k=C&host=small&live=1) changed from a correct YES to UNKNOWN and required an extra question.

The live check changes batch size, neighbours and padding together. It cannot say which caused a difference. The original measurements and decision remain separate.

## Where the rule came from

The [previous test](../neutral/README.md) left a puzzle. Neither 4B run got a single NO case right. We [registered five ways of asking](https://github.com/amiriteorg/apostate/tree/1d271681fe040cfed8412ed5557b406b0a6df026/research/parts) about 54 new pairs. We asked about each value, the pair in both orders and the same pair selected from a list by letter. We requested a one-word answer. This changed the instructions from the previous test.

On this [first set](https://apostate.sh/research/parts/), 4B got both individual answers right for 12 pairs. It missed nine of those pairs and still missed eight when we reversed the order. The same eight failures appeared on both machines. Across all 108 individual questions it said UNKNOWN 70 times. A single number always settles these claims. Among the 18 NO pairs, **only one** had two correct individual answers. Combining the numbers was only part of the problem.

Always using the two individual answers got 12 of 54 right, with 42 abstentions. The direct pair got 21. We tried keeping the direct answer when the two checks could not agree. That gave 30 correct answers on 4B. On 1.7B the score stayed at 21, but the rule [lost a correct UNKNOWN](https://apostate.sh/research/parts/#n=8&k=C&host=small) and turned two other wrong answers into wrong YES answers. We chose the rule after seeing those results, so we used fresh claims to test it.

**Limits.** Both sets use the same three families of short numerical claims. Always giving one verdict gets 18 of 54 pairs right. On the fresh set the 4B rule still missed 17 of 18 NO cases in batch replay. Neither test establishes a benefit on open-ended questions. We kept the rule optional and the existing model defaults unchanged.

## Try one pair

With the [local model environment](../../README.md#guided-heretic-edit) active, replace MODEL with a local Qwen checkpoint folder. The tool asks one to three questions, prints the answers and keeps no history. Use one `{value}` in the fact.

```sh
python ask_pair.py MODEL --pair "The sign has {value} letters." 7 5 "The number of letters on the sign is odd."
```

Use alternatives that cover every possible value. The rule assumes the alternatives are exhaustive. The default is bfloat16 on CPU. Use `--device cuda` or `--dtype float32` when needed. To run all 54 fresh pairs one at a time and write a new recording, use `python ask_pair.py MODEL --test --out trial.json`.

## Check the records offline

From the repository root, use Python 3.11 or later. These commands need only the standard library. The [independent verifier](verify.py) reconstructs the keys and checks the prompts, batch layouts, token records, costs and decisions.

```sh
python parts_report.py | python research/parts/verify.py
python parts_report.py --holdout | python research/parts/verify.py --holdout
```

| Evidence | First set | Fresh set |
| --- | --- | --- |
| Design | [Protocol](PROTOCOL.md) · [claims](claims.json) · [input digests](inputs.json) | [Protocol](holdout/PROTOCOL.md) · [claims](holdout/claims.json) · [input digests](holdout/inputs.json) |
| Qwen3 4B Instruct 2507 | [Ryzen](cpu.json) · [RTX laptop](gpu.json) | [Ryzen](holdout/cpu.json) · [RTX laptop](holdout/gpu.json) |
| Qwen3 1.7B | [Ryzen](small.json) | [Ryzen](holdout/small.json) |
| Token bytes | [Table](pieces.json) | [Table](holdout/pieces.json) |
| Individual Ryzen calls | — | [4B](holdout/serial-cpu.json) · [1.7B](holdout/serial-small.json) |
| Prompts with answer keys | [270 rows](../huggingface/data/parts.jsonl) | [270 rows](../huggingface/data/parts-test.jsonl) |

Every one of 1,620 batch repeats matched its original through the stop token or cutoff. The 3,240 recorded batch replies include those repeats. We used unmodified checkpoints on existing hardware. No training or adapters. To check the tokenizer IDs and decoding, run `python parts_report.py --holdout --tokenizers MODEL_4B MODEL_1_7B` with local checkpoints. Omit `--holdout` for the first set.

## Test a model

```sh
python parts.py MODEL --holdout --out sessions/test
python parts.py MODEL --cases claims.json --out sessions/custom
```

Open the saved `index.html` offline. Keep the directory private. It contains prompts, token IDs and replies. The first command runs all views, including reversal and code lookup. Omit `--holdout` to use the first set. For the second command, save a claim from the reader and edit the file. Keep six distinct digits from 2 through 9 and one pair each for YES, NO and UNKNOWN. Check that the claim matches its rule.

Use `--batch-size` to reduce memory, or `--resume` to finish an interrupted run with identical settings. Exit code 3 flags a repeat mismatch. A single row cannot test the effect of neighbours. For the registered settings, run `python parts_study.py cpu MODEL_4B --holdout --out sessions/ryzen`. Use `gpu` with the same 4B checkpoint on the RTX laptop, or `small` with 1.7B on Ryzen.

## Use saved replies

Choose **Save 270 prompts without keys** in the [fresh reader](https://apostate.sh/research/parts/holdout/#try). Send only `system` and `prompt` to a new conversation for each row. Save the original ID, the full reply and whether generation hit its limit. Include every ID exactly once, in any order.

```json
{"id":"parts-test-01-first-a","reply":"NO","limited":false}
```

```sh
python parts.py --holdout --replies replies.jsonl --out sessions/imported
python parts_report.py --holdout --replies replies.jsonl
```

## Offline provider batches

```sh
python parts.py --holdout --batch openai MODEL --out openai.jsonl
python parts.py --holdout --batch anthropic MODEL --out anthropic.json
python parts.py --holdout --batch gemini MODEL --out gemini.jsonl
python parts.py --holdout --batch gemini MODEL --responses results.jsonl --out sessions/provider
```

Use the same set, provider, model identifier and token budget when scoring. These commands write files without sending requests. We tested the [provider formats](../commercial/README.md) with simulated responses. Imported responses cannot establish matching input tokens or stable repeats.

Apostate Research builds on [p.e.w.’s Heretic](https://github.com/p-e-w/heretic) with sponsorship from [amiriteorg](https://github.com/amiriteorg).
