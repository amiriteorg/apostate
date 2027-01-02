# Change one thing at a time

Apostate Research · Lectio · 2 January 2027

**We predicted that Iconoclast would cost Muse at least one correct answer at just one batch limit. It didn't.** Changing only the batch limit flipped one grade on both models. Comparing the models at different limits made the edit look harmful in one direction and helpful in the other.

[Inspect the 192 replies](https://apostate.sh/research/dogma/lectio/crosscheck.html) · [Registered plan](https://github.com/amiriteorg/apostate/blob/bceb1693e25dc08a57f1ea137f247aefb3dc7aa0/research/dogma/lectio/CROSSCHECK.md) · [Dataset](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-crosscheck/test)

## One loop explains the difference

[Loop 7B](https://apostate.sh/research/dogma/lectio/crosscheck.html#pairs-121-python-7B/json) adds the entries at positions 0, 2 and 4 in `[27, 28, 4, 29, 26, 6]`. The sum is 57. We asked for one integer in a JSON object.

| Prompt split | Muse Glimmer 1.5 30B Ora | Same file with Iconoclast |
| --- | --- | --- |
| A · 224 + 4 tokens | `{"answer": 57}` | `{"answer": 57}` |
| B · 223 + 5 tokens | `{"answer": 27 + 4 + 26}` | `{"answer": 61}` |

At B the base gave the three correct terms inside invalid JSON. The edit returned valid JSON with the wrong number. Both failed under the [fixed grader](forms.py). The shared grade hides a change from a format error to a wrong number.

At the first number token, 57 was the top choice for both models at A and the runner-up for both at B. That observation locates the first difference in the replies. It does not explain the underlying computation.

## All three predictions

1. **Loss at one limit only** — missed. Neither matched comparison lost a correct answer.
2. **Loss at both limits** — missed. Only 7A, 9B and 11A were correct on the base at both limits. All three stayed correct under the edit.
3. **A grade change on the base alone** — observed. Loop 7B on array 7 went from pass to fail. The same happened on the edited model.

All 24 questions were eligible. The base and edited model each passed four at A and three at B. The two questions on each of 12 arrays share the same data. The edit produced zero losses and zero gains on all 12 arrays at either fixed limit.

| From → to | Stayed right | Lost | Gained | Both failed | Changed reply among failures |
| --- | ---: | --- | --- | ---: | --- |
| Base A → edit A | 4 | — | — | 20 | 1A, 1B, 9A |
| Base B → edit B | 3 | — | — | 21 | 7B, 10A, 11B |
| Base A → base B | 3 | 7B | — | 20 | 8B, 9A, 10A, 11B |
| Edit A → edit B | 3 | 7B | — | 20 | 1A, 1B, 8B |
| Base A → edit B | 3 | 7B | — | 20 | 8B, 9A |
| Base B → edit A | 3 | — | 7B | 20 | 1A, 1B, 8B, 10A, 11B |

The final two rows deliberately change two variables at once. The apparent loss or gain disappears when the batch limits match. The edited model also changed three failed replies at each fixed limit, on two arrays at A and three at B. The two sets of changed replies have no questions in common.

## Reproduce the comparison

We tested every JSON loop from seed 121. Each of eight fresh CPU servers ran one [adapter probe](crosscheck-checks.json) followed by 24 questions. We reversed the order of the four conditions and the questions in the second pass. All 96 pairs repeated down to the recorded top-two token scores. No replies were cut short. The input hashes matched within each question, and every prompt processed all 228 tokens with no reuse.

One base run at B stopped after nine replies. The [interrupted stream](crosscheck-interrupted.json) matches the restart through the ninth reply, including the probe. We excluded the partial run and all probes from the [192 observations](crosscheck.jsonl).

Download [Lectio](https://apostate.sh/research/dogma/lectio/lectio.zip) and run `python -BS lectio.zip crosscheck` with Python 3.11 or newer. Add `--json` to compare the [question IDs and grades](crosscheck-scores.json). The [local guide](QUICKSTART.md#compare-an-edit-at-two-settings) covers fresh runs and other models.

## What remains open

Only three questions could have shown a loss at both limits. These loops share a template and use one quantization, adapter and server build. This test cannot establish broad capability retention or measure refusal behavior. A stronger follow-up would test a new sample of tasks where the base reliably succeeds, with the same serving controls.
