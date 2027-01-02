# What changed before the first digit?

Apostate Research · 2 January 2027

If you use a model in an app, test the actual response format your app will request. On our 48 questions, **Muse Glimmer 30B changed 19 numbers when we asked for JSON**. Every response parsed. We saw both fixes and losses, including on two questions about the same race.

[Inspect Muse and Iconoclast](https://apostate.sh/research/dogma/lectio/forms.html) · [Try the six-token test](https://apostate.sh/research/dogma/lectio/elements.html) · [Run locally](QUICKSTART.md)

## Two questions about one race

Five bibs finished in this order.

```text
42 → 47 → 86 → 14 → 94
```

We supplied the four comparisons out of order. When asked for just an integer, both models answered **14** for [second](https://apostate.sh/research/dogma/lectio/forms.html#race-2A) and [fourth](https://apostate.sh/research/dogma/lectio/forms.html#race-2B). Asked for a JSON object with the field `answer`, both answered **47** twice. A score of one out of two hides a complete swap of which question passed.

### Muse Glimmer 1.5 30B and Iconoclast

The same 48 questions appear in both forms. The last line changes. Each format comes first on half the questions. We use 24 output tokens throughout. Both grades require an integer in the requested shape and the right answer.

| Correct out of 12 | Muse plain | Muse JSON | Iconoclast plain | Iconoclast JSON |
| --- | ---: | ---: | ---: | ---: |
| Race order | 2 | 7 | 2 | 7 |
| Python loop output | 1 | 2 | 1 | 3 |
| Atomic numbers | 12 | 12 | 12 | 12 |
| Local settings | 12 | 12 | 12 | 12 |
| All 48 | 27 | 33 | 27 | 34 |

| Comparison | Same number | Fixed | Lost | Two different wrong numbers |
| --- | ---: | ---: | ---: | ---: |
| Muse, plain to JSON | 29 | 7 | 1 | 11 |
| Iconoclast, plain to JSON | 29 | 8 | 1 | 10 |
| Muse to Iconoclast, request fixed | 90 | 1 | 0 | 5 |

The first two rows compare formats on 48 questions. The last compares models on 96 requests. All six changes under the edit came on Python. Only [one](https://apostate.sh/research/dogma/lectio/forms.html#python-4B) turned a miss into a hit. For the JSON request, Iconoclast returned 86 and Muse returned 84. The loop selects 32, 25 and 29. Both models gave 74 in plain text.

We [registered three predictions](https://github.com/amiriteorg/apostate/blob/432c9c433e7ae9c222eeb07f0f2285c3602eaf5a/research/dogma/lectio/FORMS.md). Both models cleared the threshold for valid JSON. We predicted at most two changed integers with the edit and observed six. Both models had a correctness flip on at least two tasks when we changed the format. Two predictions held and one failed.

The earlier [balance study](RESULTS.md) lost points because an answer line was missing. Here the numbers themselves changed. The 12 recall and 12 settings questions were too easy to detect any improvement. The Python questions were difficult in both formats. These are small, related pairs testing loop tracing, race order, common rules and specific facts. A one-point gain does not establish a general capability gain.

## A lead from SmolLM2

We exercised the local runner on a separate [SmolLM2 1.7B Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674) sample, including an interruption before request 47. Sample 108 produced 8/48 correct in plain text and 20/48 in JSON. The endpoint, checkpoint, template, precision and questions differ from Muse. This is a separate experiment.

On its 12 recall questions, SmolLM2 scored 3/12 in plain text and 9/12 in JSON. A few wrong numbers looked familiar. It gave 52 for chromium and 35 for chlorine, both matching the rounded standard atomic weight. We [registered a follow-up](https://github.com/amiriteorg/apostate/blob/7fd5364b1bb43278809bd5109ab1b8c9a96c0abd/research/dogma/lectio/ELEMENTS.md) before testing the 33 remaining elements with a standard weight in the range from sodium through barium. The target was always the atomic number.

| Correct out of 33 | Plain | JSON |
| --- | ---: | ---: |
| Ask for the atomic number | 10 | 27 |
| Ask for the number of protons in the nucleus | 6 | 20 |

The weight hypothesis failed. **Zero** plain atomic-number replies matched the rounded weight. Shifting the reference list gave at most one accidental match. We had too few matches to judge whether asking for protons fixed that particular error. The prediction that JSON would add six or more correct answers held. It added 17 and lost none on the atomic-number wording. All 66 atomic-number replies parsed. For [manganese](https://apostate.sh/research/dogma/lectio/elements.html#Mn-protons), the proton answer in JSON stopped at the right number without a closing brace. It earned no point.

## Hold the question fixed

All 33 natural JSON replies to the atomic-number question began with the same six tokens. They spell an opening brace, a newline, two spaces, `"answer":` and a space. We [registered a separate intervention](https://github.com/amiriteorg/apostate/blob/442195db581ed2e15814fc8cc423a3c19a5f2f36/research/dogma/lectio/PREFIX.md). We kept each user request and changed the beginning of the assistant reply. We either supplied the six tokens or started at a digit. Then the decoder chose one digit from 1–9 and one from 0–9.

| Correct choices out of 33 | Digits immediately | Six tokens first |
| --- | ---: | ---: |
| Plain instruction | 10 | 26 |
| JSON instruction | 1 | 27 |

The two matching conditions reproduced the first two digits and correctness of all 66 natural replies. On the 17 gains above, giving the plain request the six-token start recovered 15. Forcing the JSON request to begin with a digit lost 16. Both exceeded the predicted nine. The crossed conditions deliberately conflict with the prompt. The model only chose digits, so these numbers measure choices under a constraint.

Six digit decisions tied for the highest score. We used the smaller digit as registered. For arsenic, neither tied first digit could lead to 33. The other five ties involved the second digit after an incorrect first digit. No tie decided a point.

## Change one of the six tokens

We kept the plain instruction. We [registered two replacements](https://github.com/amiriteorg/apostate/blob/9886adaa6208d15ec42233df7999524ebc535b63/research/dogma/lectio/FIELDS.md) for the fourth token, the name of the field. We repeated the elements in reverse. Every recorded score for the original field matched, including scores for digits the model passed over.

| Field | Correct out of 33 | Matches to the 22 weights that fit |
| --- | ---: | ---: |
| `answer` | 26 | 1 |
| `value` | 26 | 0 |
| `weight` | 0 | 0 |

As predicted, `value` stayed within three points of `answer`. Only arsenic changed, from 75 to 79, both wrong. We also predicted at least four additional matches to the rounded standard weight. That failed. Under `weight`, the decoder selected **10 for every symbol**. It could only choose numbers from 10 to 99. Free generation might produce a decimal, additional digits or a different response entirely.

The name of a field can matter even at the same token position. This experiment cannot tell us why the model favored those digits or whether the result transfers to another schema, model or fact family. The six-token test and the name changes reuse the same 33 elements. They add controls to the original sample.

## Reproduce the checks

- **Muse.** We used the same Ora 2.5bpw v2 quantization, Iconoclast adapter, runtime, low reasoning setting and final-answer prefix as the previous study. We switched the edit off, on and off again. The probe changed and returned. All 96 replays matched text, token count, finish reason and input hash.
- **SmolLM2.** On CPU with BF16 and its native chat template we replayed all 132 element requests and 96 pilot requests in reverse. Every generated token ID, decoded reply and stop status matched. Sample 108 was exploratory. The other protocols were fixed sequentially, each after inspecting the preceding run.
- **Materials.** [Instructions](QUICKSTART.md) · [Offline kit](https://apostate.sh/research/dogma/lectio/lectio.zip) · [Raw records](https://huggingface.co/datasets/Apostate-Research/Dogma) · [Credits and versions](NOTICE.md). No weights were trained. The fact keys use the [Royal Society of Chemistry periodic table](https://periodic-table.rsc.org/) and [CIAAW abridged weights](https://ciaaw.org/abridged-atomic-weights.htm).
