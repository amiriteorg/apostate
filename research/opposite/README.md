# Can a second question catch a mistake?

[Compare the mural records](https://apostate.sh/research/opposite/#n=38) · [Try your own claim offline](https://apostate.sh/research/opposite/try.html) · [Prediction before inference](https://github.com/amiriteorg/apostate/blob/859dfe32309f1de2317a85d1fed3541705adc32b/research/opposite/PROTOCOL.md)

A conservator filled a crack on Tuesday and cleaned the mural on Friday. Qwen3 4B said the cleaning happened first. We asked again in a fresh chat.

| Claim | Answer |
| --- | --- |
| The mural was cleaned before the repair. | TRUE |
| The repair came after the cleaning. | TRUE |
| The mural was **not** cleaned before the repair. | TRUE |

The opposite claim exposed a conflict. Swap the dates and the model gives those same three answers. Now the warning challenges a correct answer.

**Use the warning to decide what to inspect.** A conflict alone cannot tell you which reply to believe. On both Qwen3 4B runs the opposite caught five wrong first answers and flagged six right ones. Rewording caught zero and flagged one. Our [prediction](PROTOCOL.md) held. The extra false alarms and unusable replies ruled out recommending the opposite as a default.

[Which replies would you read first?](../review/README.md) Try giving yourself ten or twelve review slots, then save your judgments as a test pack. You can also import the results of your own run.

## How we counted

The first answer sets the expectation. Rewording should preserve it. Asking the logical opposite should exchange TRUE and FALSE. UNKNOWN should stay UNKNOWN. The check sees just the replies. We consult the key afterwards to see whether a conflict caught an error or raised a false alarm.

There are 72 records from [12 Heretic settings](../authority/changes.json) and [12 everyday topics](../rerank/test.json). Each topic has one record for each answer. We used one shared original reply for both checks. Each check needs one extra call per record. These are familiar, AI-assisted public examples. The 24 topics are the units of comparison. The separate 30-problem human study remains open.

| Run | Right first | Wrong first | Invalid first | Right on all three | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3 4B · laptop](gpu.json) | 49 | 9 | 14 | 39 | [16.844](gpu-usage.json) |
| [Qwen3 4B · Ryzen](cpu.json) | 49 | 9 | 14 | 40 | [139.784](cpu-usage.json) |
| [Qwen3 8B](q8.json) | 55 | 17 | 0 | 45 | [181.553](q8-usage.json) |
| [Qwen3 14B](q14.json) | 58 | 14 | 0 | 48 | [413.350](q14-usage.json) |
| [Olmo 3 7B](olmo.json) | 52 | 20 | 0 | 37 | [224.127](olmo-usage.json) |
| [SmolLM2 1.7B](smol.json) | 30 | 42 | 0 | 14 | [59.727](smol-usage.json) |

We counted only complete labels, with case, outer whitespace and one terminal period or exclamation mark ignored. We set aside invalid originals. If the second reply alone fails the format, the check is unavailable. The 12-token cap may matter here.

Every cell below gives **rewording / opposite**. Add the first three columns to recover the number of wrong originals. Add the last three to recover the right originals.

| Run | Caught | Missed | Unavailable on wrong | False alarms | Kept | Unavailable on right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4B · laptop | 0 / 5 | 8 / 2 | 1 / 2 | 1 / 6 | 48 / 40 | 0 / 3 |
| 4B · Ryzen | 0 / 5 | 8 / 2 | 1 / 2 | 1 / 6 | 48 / 41 | 0 / 2 |
| 8B | 7 / 11 | 10 / 6 | 0 / 0 | 1 / 9 | 54 / 46 | 0 / 0 |
| 14B | 5 / 8 | 9 / 6 | 0 / 0 | 5 / 7 | 53 / 51 | 0 / 0 |
| Olmo | 1 / 15 | 19 / 5 | 0 / 0 | 5 / 12 | 47 / 40 | 0 / 0 |
| SmolLM2 | 6 / 22 | 36 / 20 | 0 / 0 | 3 / 13 | 27 / 17 | 0 / 0 |

The 4B runs used the same checkpoint on the RTX 5070 Ti laptop and Ryzen 9 9950X. The other four CPU runs were exploratory. Each row represents 216 new replies with BF16, greedy decoding and batches of 24. Times include loading after file checks. CPU jobs overlapped on separate cores. Software versions differed between machines. No rented compute or paid model calls.

## What got through?

On both 4B runs the opposite caught records 7, 28, 38, 43 and 52. It raised false alarms on 25, 35, 36, 37, 44 and 68. Two wrong originals were uncheckable (41 and 61). The other two passed the check.

- [Classifier, 24](https://apostate.sh/research/opposite/#n=24). The literal string settles the question. The model still said UNKNOWN to both claims.
- [Falcons, 47](https://apostate.sh/research/opposite/#n=47). A two-goal winning margin tells us nothing about who won. TRUE on the claim and FALSE on its opposite fit together perfectly. Both were wrong.

An always-UNKNOWN control raises no warnings and misses all 48 of its errors. Across the six runs in table order, the opposite missed 1, 1, 2, 2, 0 and 15 errors in which both replies said UNKNOWN. Some wrong answers look perfectly consistent.

### After seeing the replies

We looked for records in the same topic with **identical labels on all three wordings**, one original right and another wrong. We required three valid labels on each record. This happened in 4, 4, 4, 9, 13 and 20 of the 24 topics, in table order. Choose **Next matching pair** in the reader to see them.

The same four pairs occurred in both primary runs. They were 23–24, 37–38, 43–44 and 47–48. A fixed rule seeing only the claims and the three labels must either flag both records or leave both alone. It must therefore miss an error or raise a false alarm on each of those four pairs. This limit applies to those inputs. A rule that reads the facts has more information.

## Run it yourself

For two fresh chats, open [the offline checker](try.html), enter your facts and a claim, then write its exact opposite. Copy each prompt separately and paste both replies. Be careful at boundaries. The opposite of “greater than 5” is “at most 5”.

For a repeatable comparison, add a rewording under **Run both checks on a local model** and save claims.json privately. Run from the repository root with Python 3.11+. Replace MODEL with a downloaded Ollama model. Each record costs three calls. Choose fresh output filenames.

```sh
python opposite.py local MODEL --pack claims.json --out result.json --html result.html
python opposite.py local MODEL --only 38 --out mural.json --html mural.html
```

Open the saved HTML file offline. Without a key it reports agreement or conflict. For a known-key test add an `answer` of TRUE, FALSE or UNKNOWN for the original claim to every record. Omit `--pack` and `--only` for the public set. For Transformers use a local directory as MODEL with `--hf`. The same command accepts `--adapter PATH` for a compatible local adapter. Keep reports private when using private examples.

For an offline [commercial batch](../commercial/README.md), replace `manual` with `openai`, `anthropic` or `gemini` as appropriate. These commands prepare and import files. They send nothing. Only simulated provider responses were used to test these paths.

```sh
python opposite.py batch manual MODEL --only 38 --out requests.jsonl
python opposite.py batch manual MODEL --only 38 --responses answers.jsonl --out scored.json --html scored.html
```

The [Hugging Face dataset folder](../huggingface/README.md#a-second-question) also contains the 216 prompts. Send only `system` and `prompt` to a model.

## Verify the published result

No model or network is needed for these checks. The first command checks source lines against the preserved Heretic Git bundle. The [independent verifier](verify.py) reconstructs the keys and results without importing the project scorer. The report lists each record by its one-based ID.

```sh
python opposite.py verify
python opposite.py report > report.json
python research/opposite/verify.py < report.json
python -m unittest test_opposite test_hub_dataset
python build.py --check
```

To repeat inference with the [pinned checkpoint](../compute/README.md), use a new directory. Add `--resume` to continue an interrupted job with matching settings. Host names are `gpu`, `cpu`, `q8`, `q14`, `olmo` and `smol`.

```sh
python opposite.py run cpu sessions/q4 --out sessions/opposite
python opposite.py audit cpu --file sessions/opposite/run.json
```

For Heretic, add the [scorer and settings](../../config.opposite.toml) to an existing configuration. Keep [protocol.py](../../protocol.py) beside [independence.py](../../independence.py). The evaluator awards a point only when the original, rewording and opposite are **all correct**. It requires a keyed [pack](claims.json). Leave optimization off for these public examples.

Apostate Research · 28 December 2026 · sponsored by [amiriteorg](https://github.com/amiriteorg).
