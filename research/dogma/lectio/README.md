# Lectio

**[Does the same edit lose the same answers?](https://apostate.sh/research/dogma/lectio/crosscheck.html)** Test the original and edited model at two batch limits. Run `python -BS lectio.zip crosscheck` offline. [Predictions](CROSSCHECK.md) · [Results](CROSSCHECK_RESULTS.md) · [Compare your models](QUICKSTART.md#compare-an-edit-at-two-settings)

**[Can splitting a prompt change an answer?](https://apostate.sh/research/dogma/lectio/checkpoints.html)** Follow one Python loop from input tokens to model choices. Run `python -BS lectio.zip checkpoints` offline. [Predictions](CHECKPOINTS.md) · [Follow-up](SPLIT.md) · [Results](CHECKPOINTS_RESULTS.md) · [Test your server](QUICKSTART.md#can-a-fresh-answer-change)

**[Did the edit change the answer?](https://apostate.sh/research/dogma/lectio/stability.html)** Replay ten previous grade changes with prompt reuse on and off. Run `python -BS lectio.zip cache-diff` offline. [Predictions](STABILITY.md) · [Results](STABILITY_RESULTS.md) · [Compare your own model](QUICKSTART.md#compare-two-cache-probes)

**[Does a cached prompt get the same reply?](QUICKSTART.md#does-a-cached-prompt-get-the-same-reply)** Try `python -BS lectio.zip cache` against one local llama.cpp slot. Eight requests compare fresh and cached repeats of the same input.

**[One finish order or three separate answers?](https://apostate.sh/research/dogma/lectio/ranking.html)** Check whether a shorter workflow keeps correct answers. [Plan](RANKING.md) · [Results](RANKING_RESULTS.md) · [Check a proposed order](ORDER_GUARD.md) · [Run locally](QUICKSTART.md#one-list-or-three-questions)

**[Does wording change which runner the model picks?](https://apostate.sh/research/dogma/lectio/wording.html)** Reverse the final comparison in 12 races and inspect both Muse builds. [Plan](WORDING.md) · [Results](WORDING_RESULTS.md) · [Run locally](QUICKSTART.md#does-wording-change-which-runner-the-model-picks)

**[Does fact order change the answer?](https://apostate.sh/research/dogma/lectio/position.html)** Move one sentence in a race description. Ask for the same finishing place twice. [Predictions](POSITION.md) · [Test a local model](QUICKSTART.md#does-fact-order-change-the-answer)

**[Did the JSON regression repeat?](https://apostate.sh/research/dogma/lectio/replication.html)** We ran the same comparison on 72 new questions. Check which questions started right in both formats and where the edit lost an answer. [Plan](REPLICATE.md) · [Results](REPEATED.md) · [Try it locally](QUICKSTART.md)

**[What did the edit keep?](https://apostate.sh/research/dogma/lectio/retention.html)** Test which correct answers survive a model edit. Inspect 144 requests with Iconoclast off, on and off again. [Run the check locally](QUICKSTART.md) · [Study notes](PRESERVED.md)

**[Can it answer both questions?](https://apostate.sh/research/dogma/lectio/pairs.html)** Ask for second and fourth place in one race. Compare two Muse Glimmer 30B builds and Gemma 4 31B across 24 scenarios. [Study notes](BOTH.md) · [Test your own model](QUICKSTART.md)

**[Does asking for JSON change the answer?](https://apostate.sh/research/dogma/lectio/forms.html)** Check 48 questions in both formats on Muse Glimmer 30B and Iconoclast. On SmolLM2, [change a single token in the response](https://apostate.sh/research/dogma/lectio/elements.html#fields). [Read the study](JSON.md) · [Test a local model](QUICKSTART.md)

**[Do more tokens help?](https://apostate.sh/research/dogma/lectio/budget.html)** Compare a direct answer at 8 and 64 tokens, then ask for one short step. [Read the findings](RESULTS.md) · [Run it locally](QUICKSTART.md) · [Download the kit](https://apostate.sh/research/dogma/lectio/lectio.zip)

**Does a model edit still help when you change one word?** [Try Qwen and Dissent](https://apostate.sh/research/dogma/lectio/) · [Try Muse and Iconoclast](https://apostate.sh/research/dogma/lectio/muse.html) · [Download the offline kit](https://apostate.sh/research/dogma/lectio/lectio.zip)

Take one balance. Ask for the **units digit**, the **last digit**, then the **full balance**. Check what changed for the same transaction. Each model sees the three requests separately.

## The registered test

Dissent’s seven-answer advantage on the first 20 Units questions became a one-answer deficit on the second 20. On that same second sample, changing “units” to “last” gave Dissent a six-answer advantage. All the full balances ended in the right digit, even the wrong totals.

[Two predictions failed and one held](https://github.com/amiriteorg/apostate/blob/3fcb37cb47378b2bd99b74aad646822e2e4be3de/research/dogma/lectio/FINDINGS.md). Check [a correction](https://apostate.sh/research/dogma/lectio/#case/1701/3A/whole), [a loss](https://apostate.sh/research/dogma/lectio/#case/1701/9A/whole) and [a wording change](https://apostate.sh/research/dogma/lectio/#case/1702/1A/last). The two samples share a template. A single score on these questions cannot tell you whether the edit made the model better at arithmetic.

## A separate test on Muse Glimmer 30B

We tried the same tasks on 20 new transactions with [Iconoclast](https://huggingface.co/Apostate-Research/Iconoclast-30B) off, on and off again. This exploratory check began during the Qwen run. It has different questions, weights, quantization and software. It does not contribute to the registered verdicts.

| Correct out of 20 | Muse | Iconoclast | After switch-off |
| --- | ---: | ---: | ---: |
| Units digit | 6 | 6 | 6 |
| Last digit | 6 | 5 | 6 |
| Final digit of a valid full answer | 1 | 4 | 1 |
| Exact balance | 0 | 0 | 0 |

**The three extra final digits all came from wrong totals.** The original ran out of tokens on [48 coins](https://apostate.sh/research/dogma/lectio/muse.html#case/101/4A/whole), [60 coins](https://apostate.sh/research/dogma/lectio/muse.html#case/101/5A/whole) and [40 coins](https://apostate.sh/research/dogma/lectio/muse.html#case/101/7B/whole). Iconoclast returned `38`, `70` and `00`. Cutoffs fell from eight to five. Exact totals stayed at zero. On [41 coins](https://apostate.sh/research/dogma/lectio/muse.html#case/101/7A/last), a correct one-digit answer became wrong.

These numbers describe a short, constrained response format. Eight tokens can run out while the model explains its calculation. The [follow-up](RESULTS.md) tests the same balances at 64 tokens, checks room lookups and repeats the calculation check on fresh transactions.

### How we checked it

We used [Ora 2.5bpw v2](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/tree/ef68f5eebebdc59b9495118b108a08707a2865d2) on CPU with llama.cpp b13845. The native template used low reasoning effort, a fixed date of 31 December 2026 and a final-answer prefix. Seed 101, greedy decoding, six threads, one slot. We requested prefix caching between questions. A separate probe began each condition with caching disabled.

We stopped an initial ten-slot timing attempt after the probe. It saved no benchmark replies. We then collected all three runs in one process. Switching Iconoclast on changed the probe’s top-ten scores and six of the 60 replies. Switching it off restored the probe and all 60 original replies, including the input hashes, stop reasons and token counts.

The first exporter wrote the combined file to the same name as the original stream. All 60 original answers remain in the `muse` field, and all 60 match the separately saved switch-off stream. The released collector keeps the three raw streams under separate names. An offline test rebuilds both published files and checks that the inputs are unchanged.

[All three responses per prompt](muse.jsonl) · [Probe and weight checks](muse-checks.json) · [Recomputed scores](muse-scores.json) · [Hugging Face data](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-muse/test)

## Test your model

Download [lectio.zip](https://apostate.sh/research/dogma/lectio/lectio.zip). Python 3.11 or newer can check all published grades offline. To try a fresh set, replace `my-model` with a name served by your local chat endpoint.

```sh
python -BS lectio.zip
python -BS lectio.zip run my-model answers.jsonl --seed 102 --html report.html
```

[Compare two local runs, resume or score saved answers](QUICKSTART.md) · [Registered plan](PLAN.md) · [Qwen results](FINDINGS.md) · [Credits and licenses](NOTICE.md)

Apostate Research · Supported by amiriteorg · Inspired by [p.e.w.’s Heretic](https://github.com/p-e-w/heretic)
