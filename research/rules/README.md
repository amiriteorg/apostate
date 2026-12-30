# Can or cannot?

[Try the flag question before seeing the replies](https://apostate.sh/research/rules/#n=1&side=listed&blind=1) · [Read the plan we published first](https://github.com/amiriteorg/apostate/blob/d76f3fceb7186e9e7693471a8da008e6b79b7f36/research/rules/PROTOCOL.md) · [Make your own test](https://apostate.sh/research/rules/#export=1)

Kelly raises a blue flag. Does Kelly raise a red flag?

* If a person **cannot** have two flag colours, blue rules out red. Answer NO.
* If a person **can** have two flag colours, blue leaves the question open. Answer UNKNOWN.

Change the name to Simon. The record says Kelly and Simon are the same person, so the answers should still be NO and UNKNOWN.

**Spelling out the rule failed our test.** Qwen3 4B solved fewer of the pairs that required a change in all four runs. Under an alias it solved zero of those 24 pairs with either wording, on both Ryzen and the RTX laptop. We kept the original wording. We made no changes to the model.

## Why count pairs?

An answer can be correct by accident. Take a lookup that knows which names go together. It answers YES when the entry matches and UNKNOWN in every other case. It never reads the rule.

That gives it all 192 answers where changing the rule makes no difference. On the other 48 pairs, UNKNOWN is right once per pair. **It scores 240 out of 288 (83.3%) while missing every required change.** A lookup that also checks the rule gets 288 out of 288. Both lookups use structured entries and an alias map. We added them after seeing the first replies to illustrate what a score can hide. They do not tell us how a model arrived at an answer.

## What changed?

The [previous study](../resolve/README.md) got the person's identity right in all 96 checks on 4B, yet missed all 32 direct contradictions. Here we used 24 fresh topics. The original wording says “one label” or “one or more labels.” The rewrite says everyone has at least one label, then explicitly states whether they can have two. Within the rewrite, **cannot** and **can** differ by one token. The full rewrite changes several words and the prompt length.

Read each arrow from original to explicit. A listed name appears in the entries. An alias is a second name for the same person. Both answers have to be correct for a pair to count.

| Model and device | Run | Answers /288 | Listed changes /24 | Alias changes /24 | Stable pairs /96 | Guesses on unknowns /144 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4B · Ryzen | 24 at once | 235 → 238 | 5 → 4 | 0 → 0 | 92 → 94 | 15 → 6 |
| 4B · Ryzen | One at a time | 236 → 237 | 5 → 3 | 0 → 0 | 92 → 94 | 15 → 6 |
| 4B · RTX 5070 Ti | 24 at once | 238 → 237 | 6 → 3 | 0 → 0 | 92 → 94 | 14 → 6 |
| 4B · RTX 5070 Ti | One at a time | 236 → 236 | 6 → 2 | 0 → 0 | 92 → 94 | 15 → 6 |
| 1.7B · Ryzen | 24 at once | 199 → 202 | 2 → 1 | 4 → 3 | 72 → 75 | 52 → 53 |
| 1.7B · Ryzen | One at a time | 198 → 199 | 2 → 1 | 4 → 3 | 72 → 73 | 52 → 55 |

Every reply was a valid verdict. No run got all twelve verdicts right on a single topic with either wording.

On 4B, the total number of correct answers went up in two runs, stayed flat in one and fell in one. All four runs introduced the same two guesses about a missing person. The two guesses use the two names for that person.

On 4B in Ryzen batches, the rewrite fixed 12 answers and lost 9. It reduced unsupported guesses from 15 to 6 while introducing 2 new ones. It also reduced correct NO answers from 10 to 4 out of 48. In 36 of the 48 pairs where the answer should change, the model said UNKNOWN twice.

* [A repair](https://apostate.sh/research/rules/#n=2&side=listed&host=cpu&mode=batch) · Simon delivers in district 7. The model ruled out district 4 even when two districts were allowed. The explicit rule fixed that.
* [A loss](https://apostate.sh/research/rules/#n=1&side=listed&host=cpu&mode=batch) · The original wording got both flag answers right. The rewrite produced UNKNOWN twice.
* [A new guess](https://apostate.sh/research/rules/#n=15&side=alias&state=missing&host=cpu&mode=batch&across=1) · Jess runs three miles. Martin runs six. There is no entry for Carol or her alias Jamie. The rewrite said YES twice to “Carol runs 3 miles.”
* [A difference between runs](https://apostate.sh/research/rules/#n=14&side=listed&mode=single&host=cpu&across=1) · With the explicit one-label rule, the same cooking oil question got NO in a batch and UNKNOWN on its own.

## How to read the evidence

Each setup answered 576 prompts in batches of 24 and again in individual chats. Each topic has a matching entry, a different label or a missing entry. We asked the claim under both names and all four rules. Matching entries require YES twice. Missing entries require UNKNOWN twice. We count a definite answer on UNKNOWN as an unsupported guess.

We compared the generated tokens in each batch with those from the same questions asked individually. Out of 576 questions per setup, the counts of changed replies were 5 on 4B · Ryzen, 8 on 4B · RTX 5070 Ti, 5 on 1.7B · Ryzen. Select **Changed with batch size** in the reader, choose **Next match**, then switch runs. The four saved questions include their dataset IDs.

The 4B runs on the two devices differed on 9 of 576 replies in batches and 6 of 576 in individual chats. The laptop shared the GPU with another workload. A separate local example briefly shared CPU cores with the alias worker. We compare saved answers only. These runs are unsuitable for timing comparisons.

The [decision rule](PROTOCOL.md#counting-and-decision) required improvement for both names in every 4B run, no lost answers, no new invalid replies or unsupported guesses, at least one perfect topic per run and a shared repair under an alias. A gain in total answers alone could never pass. The 1.7B results are exploratory. The repeated runs use the same questions and weights. These synthetic examples measure behavior in this task and do not establish an internal cause.

[Two questions](../steps/README.md) tested this on 24 fresh topics. We asked whether two labels were allowed and which label the record listed, then used a fixed decision table. [Try changing just one of the model’s replies](https://apostate.sh/research/steps/#n=1&side=alias&state=missing&fix=1).

## Test your model

Use Python 3.11 or newer from the repository root. Start with one topic. Omit `--topic 1` for the full set of 576 prompts. [Open one pair in your browser](https://apostate.sh/research/rules/#n=1&side=listed&blind=1&try=1) to try it manually.

```sh
python rule_check.py --topic 1 --export --out questions.jsonl
python rule_check.py --topic 1 --replies replies.jsonl --out sessions/result
python rule_check.py MODEL --topic 1 --out sessions/local
```

Ask each question in a fresh chat with only the system message and prompt. Keep the ID locally. Save one JSON object per line, in any order. For example, `{"id":"rules-01-one-listed-1","reply":"YES","limited":false}`. Use `limited` for a cutoff. Only exact YES, NO and UNKNOWN count after trimming whitespace. Cutoffs and provider errors fail. The [commercial batch tools](../commercial/README.md) prepare and score files offline.

For local inference use a [local Qwen chat model](../compute/README.md). Add `--device cuda` for a compatible GPU, `--batch-size 1` to avoid grouping prompts or `--resume` after an interrupted run. Each scored run creates a private offline reader and a scoring file. Keep private sessions local.

### Write your own case

[Make a case in the reader](https://apostate.sh/research/rules/#export=1) or edit [this file](case.json). The three fields are a topic, a claim and a different label. Supply predicates without names. Choose labels that could go together if the rules allowed it.

```json
["team membership","plays for the red team.","plays for the blue team."]
```

```sh
python rule_check.py MODEL --case research/rules/case.json --out sessions/teams
```

The test supplies the names and makes 24 prompts. Personal cases have their own IDs. Check that the labels really are distinct. Custom text can change token counts.

## Check structured data without a model

If you already have explicit names, aliases and literal labels, the rule can be checked directly. Run the [three examples](sample.jsonl).

```sh
python roster.py --exact research/rules/sample.jsonl
```

The claim is that Simon plays for the red team. Kelly and Simon are the same person. A blue entry means NO if the label is exclusive. With `"exclusive": false` the same entry leaves the claim UNKNOWN. Adding a red entry under either name gives YES.

Omitting `exclusive` keeps the original single-label behavior. Names ignore case. Labels match literally, including punctuation. The flag selects the rule. The lookup does not parse the English rule, infer aliases or recognize synonyms. The output includes both claim verdicts and their logical OR.

## Verify the study

```sh
python rule_report.py > measurements.json
python research/rules/verify.py < measurements.json
python rules.py > records.jsonl
python roster.py --exact records.jsonl > lookup.jsonl
```

The [independent recount](verify.py) reconstructs the answer schedule, checks [fingerprints](inputs.json) and one-token differences, decodes the recorded replies, and recomputes pair counts and the decision. No model is needed. With local dependencies installed, add `--tokenizers PATH_TO_4B PATH_TO_1_7B` to rebuild prompts and check reply bytes. The last two commands check the structured version of every record. Read `left` for the listed name and `right` for the alias.

For a registered replay use `python resolve_study.py --study rules cpu MODEL --out sessions/replay` with `cpu`, `gpu` or `small`. The two 4B CPU workers used `--side listed` and `--side alias` and saved separate results. Compare both with `python rule_report.py --run sessions/listed/run.json sessions/alias/run.json`. One worker can also run both sides. Compare a full run with `python rule_report.py --run sessions/replay/run.json`. The comparison checks the settings, inputs and recorded token vocabulary. It lists the dataset IDs of changed replies for each layout. Use the private reader for other models or token vocabularies.

The [4B CPU](cpu.json), [4B GPU](gpu.json) and [1.7B CPU](small.json) files contain runtime settings, unpadded input IDs, saved reply IDs through the stop token and decoded text. [Token bytes](pieces.json) support offline inspection. The [dataset](../huggingface/data/rules.jsonl) contains all 576 prompts with keys. No fitted edits were used.
