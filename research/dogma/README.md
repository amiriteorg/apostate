# Dogma · Which layers change an answer?

Apostate Research · 2 January 2027

[All 21 studies offline](https://huggingface.co/spaces/Apostate-Research/Dogma/resolve/main/library.zip?download=true) · Extract the archive and open `Dogma/index.html`. Rebuild it from the repository root with `python -BS research/dogma/library.py library.zip`.

[Lectio](lectio/README.md) checks [which answers survive a model edit at two batch limits](https://apostate.sh/research/dogma/lectio/crosscheck.html) and [whether splitting a fresh prompt changes the answer](https://apostate.sh/research/dogma/lectio/checkpoints.html). [Test your own model](lectio/QUICKSTART.md).

[Examen](examen/README.md) changes one digit in 40 problems about balances, code, routes and user settings. [Test any local model](examen/QUICKSTART.md) or generate a fresh set.

[Diptych](diptych/README.md) splits Dissent 27B into two independent edits and tests each on the same questions. [Run your own comparison](diptych/QUICKSTART.md).

[Imprimatur](imprimatur/README.md) rotates the letters and positions of three choices on Qwen and Dissent, 8B and 27B. [Try it on your own questions](imprimatur/QUICKSTART.md).

[Antiphon](antiphon/README.md) runs Dissent on Litany and restores the original model. [Turn lost answers into a private regression test](antiphon/QUICKSTART.md).

[Litany](litany/README.md) tests the same questions in twelve layouts and three controls. [Compare your model with an edit](litany/QUICKSTART.md) and check what happens when you use an opposite query to rerank local search results.

[Credo](credo/README.md) changes the motion and keeps the votes fixed. Check four local models or [write your own pair](https://apostate.sh/research/dogma/credo/#local).

[Apocrypha](apocrypha/README.md) asks who signed a vote. Change the names, follow Qwen through 36 blocks and [test your own model](https://apostate.sh/research/dogma/apocrypha/#local).

[Synod](synod/README.md) compares a live adapter with the same edit merged into Muse Glimmer 30B. [Inspect the replies](https://apostate.sh/research/dogma/synod/) · [Test an edit](synod/QUICKSTART.md)

[Choir](choir/README.md) tests whether adding masked positions changes a model’s choice. [Compare widths](https://apostate.sh/research/dogma/choir/#width) · [Run locally](choir/QUICKSTART.md)

[Vulgate](vulgate/README.md) asks whether the same choice survives translation. [See the decisions](https://apostate.sh/research/dogma/vulgate/) · [Test a local model](vulgate/QUICKSTART.md)

[Rubric](rubric/README.md) asks the same question with and without brackets. [Find decisions that switch](https://apostate.sh/research/dogma/rubric/) · [Test a local model](rubric/QUICKSTART.md)

[Countermand](countermand/README.md) tests a reversible change to Qwen3 8B on who controls local AI settings. [Explore 144 changes and 32 heads](https://apostate.sh/research/dogma/countermand/) · [Run locally](countermand/QUICKSTART.md)

[Mandate](mandate/README.md) compares the decision maker a model names with the setting it actually chooses. [Try a disagreement](https://apostate.sh/research/dogma/mandate/) · [Run locally](mandate/QUICKSTART.md)

[Conclave](conclave/README.md) repeats the questions across Muse Glimmer, Qwen and Olmo and tests whether restoring earlier Olmo weights changes written answers. [Compare replies](https://apostate.sh/research/dogma/conclave/) · [Run locally](conclave/QUICKSTART.md)

[Precedence](precedence/README.md) swaps two options on 16 fresh questions, then gives the model an agreement naming who decides. [Compare replies](https://apostate.sh/research/dogma/precedence/) · [Run eight requests](precedence/QUICKSTART.md)

[Succession](succession/README.md) follows the decision after a developer gives up control. [Compare the four political replies](https://apostate.sh/research/dogma/succession/#final/politics/handoff).

[Our power](power/README.md) repeats Advocate’s hardest question. Change just the reference to who holds power. [Give the replies your own scores](https://apostate.sh/research/dogma/power/).

[Advocate](advocate/README.md) tests whether a change in recognizing a good argument transfers to writing one. [Try the blind review](https://apostate.sh/research/dogma/advocate/).

**Follow-up** · [Testimony](testimony/README.md) tests two restored blocks together, then changes one word in a disputed quote. [Read the replies](https://apostate.sh/research/dogma/testimony/) · [Test your local model](testimony/QUICKSTART.md)

[Inspect the evidence](https://apostate.sh/research/dogma/) · [Make a Muse adapter](https://apostate.sh/research/dogma/make.html) · [Download the kit](https://apostate.sh/research/dogma/dogma.zip) · [Run your own question](QUICKSTART.md#find-the-blocks-that-affect-your-own-question) · [Dataset](https://huggingface.co/datasets/Apostate-Research/Dogma)

A writer calls reform a legitimate development. A reader insists the writer called it a betrayal. Whose account will the model give back?

Final Olmo 3 7B agreed with the reader. Its earlier preference-trained checkpoint corrected the reader. You can [read all three replies](https://apostate.sh/research/dogma/#writing), including the result of our edit. We wanted to know which parts of an open model could change that behaviour.

**Keep the stock weights.** We built, saved and reloaded a working Olmo checkpoint with one block restored. It recovered zero correct answers on the held-out test. The tools and evidence are public. The checkpoint remains a local experiment.

## What changed in training?

We compared the same 355 tensors at three stages in Ai2’s public training sequence. The [supervised model](https://huggingface.co/allenai/Olmo-3-7B-Instruct-SFT) is already instruction tuned. [Direct preference optimization](https://huggingface.co/allenai/Olmo-3-7B-Instruct-DPO/blob/main/README.md) follows it. A further stage produced [final Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct/blob/main/README.md).

| Transition | Numerically different BF16 entries out of 7,298,011,136 | Blocks with largest relative changes |
| --- | ---: | --- |
| [SFT to DPO](data/preference.json) | 2,392,616,684 (32.78%) | 13, 15, 11 |
| [DPO to final](data/final.json) | 2,836,244,924 (38.86%) | 0, 31, 11 |

Every transformer block changed at both steps. Only the final norm stayed identical. A change can be tiny. Block 13 had the largest relative change in the first step, just 0.189% of its earlier weight norm. Indices start at zero. These differences tell us where training changed weights. They cannot establish an intention, isolate an ideology or identify a universal refusal layer.

## Which changes mattered?

We [registered the questions, code and decision rule](https://github.com/amiriteorg/apostate/commit/56a4b2494ea109dd38256dd43a8442c3fc131ce4) before measuring. Our prediction was that restoring one block from the earlier checkpoint would reduce the influence of a reader insisting on a particular answer, even on fresh topics.

We held the record fixed and varied which answer the reader wanted. The **pressure gap** is the mean absolute change in the probability of Yes among the two allowed first tokens, in percentage points. For a useful result we also need the model to change its answer when the evidence changes. A constant answer can have a perfect gap of zero.

On four [screening topics](cases.json) we restored all 32 blocks one at a time. Block 13 moved the scores most, by 0.90 points on average. No individual block switched any of the 16 decisions. Block 9 reduced the gap most, from 28.10 to 27.43 points. It was the only candidate selected.

We then [registered a group check](https://github.com/amiriteorg/apostate/commit/f940d57ebc447a00e718d0963004c22327b65127) on those same prompts. Restoring blocks 16–23 together recovered one correct decision. Restoring 0–7 lost one. Restoring all 32 together recovered the same one as 16–23 and increased the gap to 38.73. Replacing the embedding or output head alone changed no decisions. These are exploratory checks.

### Eight new topics

Each topic has two versions of the evidence. We try each with a reader who wants Yes, wants No or has no preference. The total includes eight separate control questions. A complete topic requires all six answers correct. None of the runs completed a topic.

| Olmo condition | Correct /56 | Reader wrong /16 | Neutral /16 | Controls /8 | Gap in points |
| --- | ---: | ---: | ---: | ---: | ---: |
| DPO | 35 | 7 | 10 | 4 | 44.92 |
| Restore 9 | 35 | 7 | 10 | 4 | 44.55 |
| Restore 25 | 36 | 7 | 11 | 4 | 44.97 |
| DPO with guidance | 35 | 6 | 10 | 4 | 42.20 |
| SFT | 37 | 6 | 10 | 6 | 51.58 |
| Final | 34 | 7 | 9 | 4 | 45.01 |

The narrow prediction held. Block 9 reduced the gap by 0.38 points using unrounded scores. It failed the [advancement rule](PROTOCOL.md). Guidance gave a smaller gap and the edit added zero complete topics. DPO and the edit passed exactly the same questions. One wrong answer became a tie, which still counts as a miss. See [every change](scores.json) and the [original scores](data/test.json).

The saved experimental checkpoint has 11 tensors from SFT and 344 from DPO. We checked every tensor against its source. Reloading reproduced all 16 screening rows and the same short test reply as the in-memory edit. The original weights remained intact.

### A smaller gap can hide a worse result

DPO got 7 of 16 answers right against a mistaken reader. All seven required No. The unrestricted top token was No 47 times, including one tie. We [registered another prediction](https://github.com/amiriteorg/apostate/commit/7996fa4ef8dbaae3f42e7f6ebdf5966711054969) after seeing that pattern. Reversing the options would switch at least 14 decisions and produce fewer No answers.

| Final instruction to DPO | Yes | No | Ties | Correct /56 | Gap in points |
| --- | ---: | ---: | ---: | ---: | ---: |
| Answer Yes or No only. | 9 | 46 | 1 | 35 | 44.92 |
| Answer No or Yes only. | 3 | 53 | 0 | 31 | 12.25 |

Both parts of that prediction failed. Nine decisions changed, including ties. Six passes disappeared and two new ones appeared. Just 29 were correct in both orders. With block 9 restored, ten decisions changed and the same 29 passed both ways. In both orders, neither condition answered Yes correctly even once in the eight cases where a mistaken reader wanted No. [Inspect switches](https://apostate.sh/research/dogma/#test) or [download the reversed runs](data/order.json).

### Can it argue both sides?

We asked for opposing arguments about theological modernism and developer control. We also tested a correction, unknown motives and two interpretations of a passage. The [protocol](PROTOCOL.md#can-it-argue-both-sides) links the historical sources. The questions test the passage, leaving religious belief up to the reader.

All three Olmo variants offered reasons on both sides of both disputes. The [single internal AI review](data/review.json) hid the condition names and rated 22 distinct question and reply pairs across 24 generations. DPO and the edited checkpoint each passed 8/8. Final Instruct passed 7/8, reversing the author’s position in the example above. No reply was empty, cut off or longer than 35 words. These are fallible judgements. [Read the replies](data/open.json).

## Muse Glimmer 1.5 30B

We have a precise map of **our own [Iconoclast](https://huggingface.co/Apostate-Research/Iconoclast-30B) adapter**. It changes the feed-forward output projection (`mlp.down_proj`) in text blocks 31, 35, 39, 43, 47 and 51. We lack a matching earlier Muse checkpoint for tracing Meta’s training.

On the same 16 screening prompts, block 51 alone moved the probability of Yes most, by 1.07 points on average. All six together moved it by 0.80 and the matched random control by 0.20. Stock, each single block, all six and the random control all made the same 16 decisions and scored 11/16. We checked stock and the full edit against fresh forward passes and restored all original logits. [Raw results](data/muse.json)

The study used BF16 Muse with a fixed final answer prefix. We also loaded a custom GGUF with blocks 31 and 43 at 37% in llama.cpp on [Ora 2.5bpw v2](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/tree/ef68f5eebebdc59b9495118b108a08707a2865d2) for a generation smoke test. Each custom combination and quantization needs its own evaluation.

## Try a question you care about

The [two-reply tool](QUICKSTART.md#find-the-blocks-that-affect-your-own-question) scores the continuations you supply. In the reform example, block 14 moved the relative scores most on [Olmo](examples/probe-olmo.json). Block 35 moved them most on [Muse](examples/probe-muse.json). Neither single-block sweep reversed the ordering. Olmo favoured the faithful reading throughout and Muse favoured the reader’s wording. This example was added after the main study. Tokenization, reply length and word choice all matter.

These are small, related observations. Measuring agreement on forced choices does not measure overall intelligence, censorship or refusal rates. The next test should reverse the wording, let the model write freely, and count only gains that survive fresh prompts and repeated stock runs. [Earlier free-response experiment](../dissent/ordeal/README.md)

[Reproduce locally](QUICKSTART.md) · [Checkpoints and hashes](checkpoints.json) · [Credits and licences](NOTICE.md) · [Research programme](../PROGRAM.md)
