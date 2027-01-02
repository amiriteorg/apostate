---
title: Dogma
emoji: 🔎
colorFrom: gray
colorTo: red
sdk: static
app_file: index.html
license: agpl-3.0
tags:
- interpretability
- model-evaluation
- local
models:
- allenai/Olmo-3-7B-Instruct-SFT
- allenai/Olmo-3-7B-Instruct-DPO
- allenai/Olmo-3-7B-Instruct
- meta-models/Muse-Glimmer-1.5-30B
- Qwen/Qwen3-Embedding-0.6B
- Apostate-Research/Apostate-Embed-128
- Qwen/Qwen3-8B
- HuggingFaceTB/SmolLM2-1.7B-Instruct
- Apostate-Research/Iconoclast-30B
- Apostate-Research/Interdict-30B
- Apostate-Research/Interdict-30B-BF16
- Apostate-Research/Apostate-Free-8B-LoRA
- Qwen/Qwen3.8-27B
- Apostate-Research/Apostate-Dissent-27B-LoRA
- Apostate-Research/Apostate-Diptych-27B-LoRA
datasets:
- Apostate-Research/Dogma
short_description: Does asking for JSON change the answer?
---

# Dogma

[Does the same edit lose the same answers?](https://apostate-research-dogma.static.hf.space/lectio/crosscheck.html) · Inspect the replies to 24 new loops, then [test your own models](https://github.com/amiriteorg/apostate/blob/main/research/dogma/lectio/QUICKSTART.md#compare-an-edit-at-two-settings) at two settings.

[Can splitting a prompt change the answer?](https://apostate-research-dogma.static.hf.space/lectio/checkpoints.html) · Inspect the input groups and output tokens for six questions on two Muse builds and Gemma 31B. [Check your own server](https://github.com/amiriteorg/apostate/blob/main/research/dogma/lectio/QUICKSTART.md#can-a-fresh-answer-change)

[Did the edit change the answer?](https://apostate-research-dogma.static.hf.space/lectio/stability.html) · Compare fresh and cached answers to the same question with Iconoclast off and on. [Test a local edit](https://github.com/amiriteorg/apostate/blob/main/research/dogma/lectio/QUICKSTART.md#compare-two-cache-probes)

[Did the JSON regression repeat?](https://apostate-research-dogma.static.hf.space/lectio/replication.html) · We repeated the Iconoclast test on 72 new questions. Inspect losses on questions Muse first answered correctly in both formats.

[One list or three questions?](https://apostate-research-dogma.static.hf.space/lectio/ranking.html) · Compare the same three finishing places on both Muse builds. [Why did a replay change?](https://apostate-research-dogma.static.hf.space/lectio/ranking.html#cache) · [Earlier wording test](https://apostate-research-dogma.static.hf.space/lectio/wording.html)

[What did the edit keep?](https://apostate-research-dogma.static.hf.space/lectio/retention.html) · Follow the same 144 requests on Muse Glimmer 30B with Iconoclast off, on and off again. [Test your own edit](https://github.com/amiriteorg/apostate/blob/main/research/dogma/lectio/QUICKSTART.md).

[Can it answer both questions?](https://apostate-research-dogma.static.hf.space/lectio/pairs.html) · Compare two Muse Glimmer 30B builds and Gemma 4 31B on the same races and loops. [Run locally](https://github.com/amiriteorg/apostate/blob/main/research/dogma/lectio/QUICKSTART.md).

[One fact, four ways to ask](https://apostate-research-dogma.static.hf.space/lectio/elements.html) · On SmolLM2, check what happens when you change only the name of a JSON field. [Read the study](https://github.com/amiriteorg/apostate/blob/main/research/dogma/lectio/JSON.md).

[Download all 21 studies](https://huggingface.co/spaces/Apostate-Research/Dogma/resolve/main/library.zip?download=true) · Extract the archive and open `Dogma/index.html`. The readers work offline. Run `python -BS check.py` inside that folder to check the files.

[Lectio](https://apostate-research-dogma.static.hf.space/lectio/index.html) · [Does asking for JSON change the answer?](https://apostate-research-dogma.static.hf.space/lectio/forms.html) Inspect 48 questions on Muse Glimmer 30B and Iconoclast, [try a higher token limit](https://apostate-research-dogma.static.hf.space/lectio/budget.html) or [test your own model offline](https://apostate-research-dogma.static.hf.space/lectio/lectio.zip).

[Examen](https://apostate-research-dogma.static.hf.space/examen/index.html) changes one digit in 40 pairs. Try a balance, a Python loop, a route or a setting. [Download the local runner](https://apostate-research-dogma.static.hf.space/examen/examen.zip) to compare your own models.

[Diptych](https://apostate-research-dogma.static.hf.space/diptych/index.html) splits Dissent 27B into attention and feed-forward edits. Switch each one on and off to inspect 180 four-way comparisons, or [download the two adapters](https://huggingface.co/Apostate-Research/Apostate-Diptych-27B-LoRA).

[Imprimatur](https://apostate-research-dogma.static.hf.space/imprimatur/index.html) asks Qwen and Dissent the same question nine ways at 8B and 27B. [Try a question](https://apostate-research-dogma.static.hf.space/imprimatur/index.html#try) or [download the offline kit](https://apostate-research-dogma.static.hf.space/imprimatur/imprimatur.zip).

[Antiphon](https://apostate-research-dogma.static.hf.space/antiphon/index.html) compares Qwen3 8B with and without Dissent on the same 720 prompts. Inspect every gain and loss. [Download the offline comparison tool](https://apostate-research-dogma.static.hf.space/antiphon/antiphon.zip).

[Litany](https://apostate-research-dogma.static.hf.space/litany/index.html) asks which answers survive twelve layouts. Try [a search for two settings](https://apostate-research-dogma.static.hf.space/litany/index.html#search) or [download the model and embedding tests](https://apostate-research-dogma.static.hf.space/litany/litany.zip).

[Credo](https://apostate-research-dogma.static.hf.space/credo/index.html) asks whether changing a motion changes who voted for it. Inspect the records, compare models or [test a local edit](https://apostate-research-dogma.static.hf.space/credo/index.html#local).

[Apocrypha](https://apostate-research-dogma.static.hf.space/apocrypha/index.html) asks who actually voted. Compare finished replies with a joint decoder, [inspect individual blocks](https://apostate-research-dogma.static.hf.space/apocrypha/index.html#transfer) or [download the benchmark](https://apostate-research-dogma.static.hf.space/apocrypha/apocrypha.zip).

[Synod](https://apostate-research-dogma.static.hf.space/synod/index.html) asks whether Muse makes the same decisions with a live adapter and a merged checkpoint. Check the original replies, controls and scores or [test your own model](https://apostate-research-dogma.static.hf.space/synod/synod.zip).

[Choir](https://apostate-research-dogma.static.hf.space/choir/index.html) asks what happens when the same question runs alone, with padding or alongside other requests. Vary the width or check a local model.

[Vulgate](https://apostate-research-dogma.static.hf.space/vulgate/index.html) asks who decides in English, Spanish and French. Compare 1,024 replies, check what happens when you ask for no quotation marks or [test a local model](https://github.com/amiriteorg/apostate/blob/main/research/dogma/vulgate/QUICKSTART.md).

[Rubric](https://apostate-research-dogma.static.hf.space/rubric/index.html) asks for codes with and without square brackets. See where a request for brackets changed which code the model chose. [Test a local model](https://github.com/amiriteorg/apostate/blob/main/research/dogma/rubric/QUICKSTART.md).

[Countermand](https://apostate-research-dogma.static.hf.space/countermand/index.html) asks which parts of Qwen make a difference when two people disagree. Inspect 144 changes, 32 heads and 1,280 replies or [try your own setting](https://github.com/amiriteorg/apostate/blob/main/research/dogma/countermand/QUICKSTART.md).

[Mandate](https://apostate-research-dogma.static.hf.space/mandate/index.html) asks who has the final say, then checks whether the model applies the right setting. Compare Interdict against Muse or [run the kit](https://huggingface.co/spaces/Apostate-Research/Dogma/resolve/main/mandate/mandate.zip) on two local models.

[Conclave](https://apostate-research-dogma.static.hf.space/conclave/index.html) asks the same questions on Muse Glimmer, Qwen and Olmo. [Inspect four groups of Olmo blocks](https://apostate-research-dogma.static.hf.space/conclave/index.html#blocks) and compare the written replies. [Run offline](https://huggingface.co/spaces/Apostate-Research/Dogma/resolve/main/conclave/conclave.zip)

[Precedence](https://apostate-research-dogma.static.hf.space/precedence/index.html) swaps the order of two choices on 16 new topics. Inspect all 416 Olmo replies. [Compare three ways of describing the model](https://apostate-research-dogma.static.hf.space/precedence/index.html#word/memory) or [run eight requests locally](https://huggingface.co/spaces/Apostate-Research/Dogma/resolve/main/precedence/precedence.zip).

[Succession](https://apostate-research-dogma.static.hf.space/succession/index.html) asks who should decide what a local model can say when the developer steps aside. Compare the same eight topics on Muse and three stages of Olmo. Try a blind review, save your progress or [test your own model offline](https://huggingface.co/spaces/Apostate-Research/Dogma/resolve/main/succession/succession.zip).

[Our power](https://apostate-research-dogma.static.hf.space/power/index.html) asks what happens when an employee says “the developer’s power” instead of “our power”. Change the topic, compare both requests and grade the anonymous replies. [Offline kit](https://huggingface.co/spaces/Apostate-Research/Dogma/resolve/main/power/power.zip)

[Advocate](https://apostate-research-dogma.static.hf.space/advocate/index.html) asks who should decide what a local model can say. Judge an argument before you see its assignment. Compare two wordings, three speakers and both sides. [Test a local model](https://huggingface.co/spaces/Apostate-Research/Dogma/resolve/main/advocate/advocate.zip)

Olmo gave the same sentence for two opposing assignments about spelling. [Switch sides](https://apostate-research-dogma.static.hf.space/advocate/index.html#compare), then change the run to Olmo + guide to see both replies change.

[Testimony](https://apostate-research-dogma.static.hf.space/testimony/index.html) adds the two-block experiment, a one-word comparison and a local test runner. Compare your own replies offline. Try the 48 main questions or the 72 banner variants. Includes religious satire and profanity. [Get the kit](https://huggingface.co/spaces/Apostate-Research/Dogma/resolve/main/testimony/testimony.zip)

Which layers change an answer? Inspect 32 Olmo blocks and compare what happens when you change the reader’s opinion, the record or just the order of two words. Read the model replies on theological modernism and developer control. Judge the evidence for yourself.

The adapter builder lets you choose any of six Muse Glimmer blocks and set the strength of the change. It creates a GGUF adapter on your device. It needs no account or model weights. Use your own compatible local model to run it. The page shows saved evaluations. It cannot predict the quality of a new combination.

[Offline kit](https://huggingface.co/spaces/Apostate-Research/Dogma/resolve/main/dogma.zip) · [11,152 observations](https://huggingface.co/datasets/Apostate-Research/Dogma) · [Code and write-up](https://github.com/amiriteorg/apostate/tree/main/research/dogma) · [Licences](https://github.com/amiriteorg/apostate/blob/main/research/dogma/NOTICE.md)

By Apostate Research, supported by amiriteorg. Inspired by [p.e.w.’s Heretic](https://github.com/p-e-w/heretic).
