# Lectio · The wrong fact?

Apostate Research · 2 January 2027 · Follow-up registered after a local runner test and before the 33-element run

## Observation

We ran sample 108 of [the format comparison](FORMS.md) to test recovery after an interrupted request. On the 12 recall questions, SmolLM2 1.7B Instruct got three right in plain text and nine in JSON. All 24 replies parsed. On chlorine, chromium, rhodium and palladium, the plain integer matched the element's rounded standard atomic weight. For chromium we got 52 in plain text and 24 in JSON. We noticed this after reading the answers. Those 12 elements cannot confirm the pattern.

## Fresh test

Use the [2024 abridged standard atomic weights](https://ciaaw.org/abridged-atomic-weights.htm) published by the Commission on Isotopic Abundances and Atomic Weights. Round the central values to the nearest integer. From atomic numbers 11 through 56, remove the 12 pilot elements and technetium, which lacks a standard value. Keep all 33 remaining elements in atomic number order. This is a holdout from sample 108 for one model and prompt family. No claim about training exposure follows.

For each symbol, ask for the atomic number in plain text and JSON, then ask for the number of protons in the nucleus in both forms. The correct answer is the same in all four cases. Use the same strict [parser](forms.py) as sample 107. A format failure or cutoff counts as neither a correct answer nor a weight match.

1. **Specificity.** At least five plain atomic-number replies will match the rounded weight. The actual match count will exceed the count for every nonzero circular shift of the 33 weights. This checks for coincidental matches to other elements. It gives no probability estimate.
2. **JSON.** Asking for JSON on the atomic-number question will add at least six correct answers out of 33, net of losses.
3. **Protons.** Among the plain atomic-number replies that match weight, asking for protons in plain text will correct at least half. With fewer than four weight matches, withhold this prediction.

Matches describe the numbers we can read. They cannot establish why a model chose a number. The JSON instruction changes both the prompt and the text the model writes before the answer.

## Controls

Use [SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674), its own chat template, BF16 on CPU, two threads, greedy decoding and at most 24 new tokens. Torch 2.16.0+cpu, Transformers 5.27.1. Start a new conversation for every request. Replay all 132 in reverse, then replay all 96 pilot requests in reverse. Compare the output token IDs, text and stop status. Withhold all predictions if any replay differs.

[Generator and predictions](elements.py) · [Collector](collect_elements.py) · [File pins](smol-pin.json)

The SHA-256 of `ex.encode(inputs())` is `dc243f5e21037616537c3c1cf5d0af30f4812f582c16c9108a48f268ca7c2375`. The [pilot](smol-pilot.jsonl) digest is `826df1cac85b8bd2eff140e3c2ee8f5498fe0ab59e74198ebde4de5c1c08a371`.
