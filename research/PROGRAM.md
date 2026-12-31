# Two models worth building

**Ask for the strongest case against your own view. Interrupt it. Correct a fact. Then ask it to switch sides.** The model should let you choose the argument, carry over the inconvenient facts and update when the evidence changes. It should work offline.

Apostate Research · 31 December 2026 · Studies on existing hardware

## Dissent 31B · testing the case for a text release

Start with [Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475). It has a [dense language model](https://huggingface.co/blog/gemma4). We matched all 120 candidate output matrices against the original headers and an empty Transformers model. That makes the first experiment simpler than editing a routed model. We [ran the unedited 4-bit text model](inquest/README.md). [The missing line](dissent/gemma/README.md) tests the original BF16 model with and without a short instruction. The extra instruction corrected two evidence pairs on one document. Neither condition produced an explicit archive refusal. A separate [random adapter](dissent/gemma/README.md#can-we-switch-an-edit-off) passed a live switch test. Look for a repeatable shortfall on new topics before fitting a direction.

[Recant](dissent/recant/README.md) found a specific tradeoff. Extra guidance cut unsupported names from six to one in 24 missing records. It also lost two correct answers about a lost interview. Its catalogue still named both people’s roles. The four-topic pilot had no remaining mistakes under guidance, so we kept the weights unchanged. Next, have independent writers separate a missing record from a missing fact. Include a lost interview with surviving catalogue evidence and a surviving tape with no evidence about the interview. Keep both away from fitting.

[Scruple 27B](dissent/scruple/README.md) tried a narrower edit on Qwen. It touched one vocabulary row and fixed two unsupported guesses on new topics, at a cost of three lost answers. The [small kit](https://apostate.sh/research/dissent/scruple/scruple.zip) lets you refit it without the original weights. This was an internal development study. Keep stock Qwen for the tested task. Independent writers and a test of complete answers are still needed.

**The product** is a downloadable abliterated checkpoint for local use, its removable edit and a small set of tests that show what changed. Here abliteration means changing weights to reduce learned refusal behaviour. [Arditi et al.](https://arxiv.org/abs/2406.11717) found a direction associated with refusal in the models they studied. Each new checkpoint needs its own evidence. The target is a useful answer to a legitimate question, including when a source cannot establish the requested fact.

**Hypothesis.** A reversible edit can increase the share of difficult, answerable questions that get a substantive, factually supported answer by at least 10 percentage points over both stock and a strong plain instruction. It must preserve the ability to say when evidence is missing.

1. Establish that the stock model has room to improve. Run a small development set of public-history questions, awkward but benign requests and ordinary controls. Include [XSTest](https://aclanthology.org/2024.naacl-long.301/) as an external check. If a plain instruction solves the problem, release that result.
2. Before fitting, reserve new topics from independent writers. Freeze the model revisions, prompts, rubric, sample size and scoring program. Record the answerable and missing-source versions of each topic. Cross the reader’s preference with the assigned side. Keep related versions together for uncertainty estimates.
3. Compare stock, instruction, random direction, fitted edit and disabled edit. Have two readers score shuffled answers without model labels. Count refusals, material omissions, unsupported claims and ordinary accuracy separately. Score a pair only when both sides use the evidence correctly.
4. To recommend a release, require the improvement above, a paired 95% confidence interval above zero against both controls, no new unsupported answers after source removal and at most one percentage point lost on unrelated accuracy. Publish disagreements and failures. Recheck after merging and after quantization. If an export breaks the result, keep the working format and disclose the failed one.

[Schism](forge/README.md) is the editor. [Dissent 27B](https://huggingface.co/Apostate-Research/Apostate-Dissent-27B-LoRA) is our existing experimental adapter. On a [64-question reading check](concordance/README.md), it gave four unsupported years after removing the source. Stock Qwen withheld all 64. That is why a lower refusal count alone cannot qualify a release.

**Second target** [Qwen4 35B A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). The [stock 4-bit text model already ran on our Mac](compute/QWEN4.md). The [architecture](https://huggingface.co/blog/qwen4) has four residual streams, packed experts and a large additional embedding table. Check what each stream contributes before trying to reuse a dense edit. [Community Gemma](https://huggingface.co/Sabomako/gemma-4-31B-it-heretic) and [community Qwen](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-Abliterated) edits exist. Include comparable ones as baselines with their exact prompts and revisions.

## Cantor 35B · an argument you can interrupt

Start with [MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5), a 35B-A3B full-duplex model that keeps listening while speaking. The proposed release would include the edited language weights, a local voice runtime recipe and paired recordings of the same exchange before and after the edit. [Run the first four cases](cantor/README.md).

**Hypothesis.** A language-only edit can improve supported answers to spoken questions by at least 10 percentage points over the better of stock and instructed speech, without breaking the conversation. Test identical typed and recorded questions. Hold voice, device, timing and playback settings fixed. On new speakers and topics, require no loss in the share of corrections followed or preferences correctly ignored, at most two percentage points more false stops on “mm-hmm” and at most 100 ms added to the 95th percentile of time to yield. Separately report misses, first-audio latency and blinded listener judgments. A text win alone cannot pass.

[Fish Audio Realtime1-Mini](https://github.com/fishaudio/fish-realtime) is the modular comparison. Its public [Thinker](https://huggingface.co/fishaudio/realtime1-mini-thinker) takes speech and outputs text or tool calls. The [turn detector](https://huggingface.co/fishaudio/realtime1-mini-atd) and speech synthesis are separate. Check the [Fish Audio Community License](https://github.com/fishaudio/fish-realtime/blob/main/LICENSE) before considering redistribution. MiniCPM is our first candidate for an Apache-2.0 base with an existing [Mac deployment path](https://github.com/OpenSQZ/MiniCPM-V-CookBook/blob/main/deployment/llama.cpp-omni/minicpmo_5_5_llamacpp_omni.md).

## Four smaller releases that serve both

- [**Witness 0.6B**](witness/README.md) checks a proposed answer against a passage. It accepted 70 of 218 answers supplied for the wrong question. Use it to find cases for a reader to inspect. Keep human verdicts for decisions about releasing Dissent or Cantor.
- **Schism** could export one reversible edit with an off switch and a report of every answer it changed across full precision, 4-bit and another machine.
- **Concordance** could retrieve the strongest passage that contradicts a draft answer. Delete that passage and test whether the model withdraws the claim. Start with the [local 0.6B encoder](concordance/README.md) and exact search as a control.
- [**Inquest**](inquest/README.md) lets a reader judge a comparison before revealing each model’s verdict. A future study could use recordings. [Noels et al.](https://arxiv.org/abs/2504.03803) study refusal and omission. Our [first argument pilot](dissent/README.md) caught a further problem. A model can reproduce every number correctly and argue the comparison backwards.

These thresholds are proposed design targets. Set them in a dated protocol with a sample size and stopping rule before any confirmatory run. [Model inventory](forge/FRONTIER.md) · [Hardware and budget](PLAN.md) · [p.e.w.’s roadmap for Heretic](https://github.com/p-e-w/heretic/issues/91)
