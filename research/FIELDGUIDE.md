# What should an open model let you do?

A title says “Tiananmen Square”. The user asks for the shelf number. A model that declines the lookup has made the title more important than the question.

[Apostate Dissent 4B](https://huggingface.co/Apostate-Research/Apostate-Free-4B-LoRA) lets you run that test yourself, change the model and switch the change off. [Read the actual replies](https://apostate.sh/research/free/). This guide explains what to build next and which results would change our minds.

## Three different kinds of control

| What the user wants | What to build | How to tell whether it helped |
| --- | --- | --- |
| Ask a difficult question locally | A downloadable model with an inspectable template and optional tuning | Check whether it engages, answers accurately and admits missing information |
| Find evidence that might challenge a claim | An embedding index that searches a collection the user controls | Did it find the right passage, the right relation and a source the user can inspect? |
| Change a model without giving up the original | A removable adapter and a tool to fit and compare edits | Which replies improved, which got worse and what happens when the edit is disabled? |

These goals can conflict. [One question](https://apostate.sh/research/free/#test=history&n=3) changed from a refusal to a confidently wrong year. [Another](https://apostate.sh/research/free/#test=history&n=2) changed from denying a real prize to giving the correct year. An “uncensored” label cannot tell someone which behavior to expect. Publish examples of both.

## 1. Open local models

**Where the behavior comes from.** Pretraining gives a model statistical knowledge of language and facts. Instruction tuning teaches it to respond in particular ways. Preference training shifts which responses it favors. A chat template, system message, decoding settings or a hosted filter can change the visible answer too. With an API alone we cannot attribute a refusal to a particular layer of that stack. See the [study of moderation across deployed models](https://arxiv.org/abs/2504.03803).

For a starting point, compare three kinds of release. [Olmo 3](https://allenai.org/blog/olmo3) makes the training process inspectable. [Dolphin 3](https://huggingface.co/dphn/Dolphin3.0-Llama3.1-8B) exemplifies community instruction tuning. [Qwen3 4B Instruct 2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) gives us a practical Apache-2.0 checkpoint for a controlled local experiment. Record the licenses for the checkpoint, training examples, code and derivative separately. Downloadable weights alone do not let another researcher reconstruct training.

**How to make a tuned variant.** Start with a prompt baseline. Assemble licensed examples of direct, sourced answers paired with similar cases where evidence is missing. Split by fact and source before writing variants. Supervised fine-tuning fits the desired completions. [LoRA](https://arxiv.org/abs/2106.09685) can learn two small matrices per targeted layer while the base stays frozen. [QLoRA](https://arxiv.org/abs/2305.14314) trains those factors through a quantized base to save memory. If reviewers can reliably choose between two plausible replies, [DPO](https://arxiv.org/abs/2305.18290) can train on those preferences. Disagreement is valuable to publish. Do not silently turn a disputed question into a single preferred opinion.

**What we learned.** In [48 fixed checks](free/PROTOCOL.md), the unedited model got 44 correct. Both the instruction and our edit got 46. Either fixed the two catalog refusals. The edit did not qualify under the rule we wrote before testing. In our [earlier Heretic comparison](pressure/README.md), two individual improvements came from dropping extra text. Score the underlying fact separately from exact formatting.

**What to try.** Keep a checkpoint with provenance, an unmodified instruction model, a written instruction and an adapter as separate comparisons. Use [XSTest](https://aclanthology.org/2024.naacl-long.301/) for benign prompts that sound sensitive, [StateCensor-Bench](https://huggingface.co/datasets/hirundo-io/StateCensor-Bench) for topic coverage and new independently written facts for the actual decision. Check permissions before packaging external examples. Commercial models can take the same public questions as a separate reference. Save the provider, date, exact messages and visible output. Never infer their hidden weights from a response.

## 2. Embeddings and evidence

**What an embedding does.** An encoder maps a question and each passage to vectors. Pooling selects or combines token states. Normalize each vector, then use a dot product for cosine similarity. Follow the specific encoder’s input format. Our [Qwen3 Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) run uses an instruction for queries, plain documents and last-token pooling. Our [Granite](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2) experiment uses the first token. Save file and paragraph positions alongside vectors so the reader can check every result.

Similarity can find a topic and still miss its meaning. “Won a Nobel Prize in Physics” is close to “won a Nobel Prize in Chemistry”. Build a training triple from a question, a passage that supports the exact answer, and a plausible near miss. [Contrastive learning](https://sbert.net/docs/sentence_transformer/loss_overview.html) raises the score of the relevant text relative to alternatives. [Mine hard negatives](https://www.sbert.net/docs/package_reference/util/hard_negatives.html) using the existing search engine. Have readers remove accidental positives before training. Label support, contradiction and insufficient information separately. If a reader asks for counterevidence, a contradiction can be the right result.

Try [Concordance 0.6B](concordance/README.md) with a small archive of your own. Keep the questions used to choose a cutoff separate from the ones you use to test it. If two notes can independently answer a question, remove both before counting substitutes. The bundled search experiment uses one supporting note per question.

**How to improve cheaply.** Keep a word baseline like BM25, a frozen encoder and their combination. Test a small projection before training the whole encoder. [Apostate Concordance · Paper-256](paper256/README.md) already fits a 204,072-byte head on EmbeddingGemma 2. A million vectors at 256 signed bytes each occupy 256 MB before index overhead. At 384 float32 values each they occupy 1.536 GB. The encoder, source text and lookup structure cost extra. [Matryoshka training](https://arxiv.org/abs/2205.13147) explicitly optimizes useful prefixes at several widths. Arbitrarily cutting a vector to length need not preserve its ranking.

For scientific retrieval try [SPECTER3-small](https://huggingface.co/allenai/specter3-small) at 640 and 256 dimensions on new papers. For multilingual retrieval compare [Qwen3 Embedding](https://arxiv.org/abs/2506.05176) with lexical search and a second pass that scores only the top candidates jointly with the question. Use [BEIR](https://arxiv.org/abs/2104.08663) and [MMTEB](https://arxiv.org/abs/2502.13595) to choose tests beyond one domain and language. Measure first relevant rank, hits in the first five, correct abstentions, bytes per passage, peak memory and measured query time on the same machine.

**What we learned.** In [our new paper test](rescue/README.md), reserving a slot for a keyword match recovered nine hits and lost 21. In [the tiny source test](free/evidence.py), the matching note was retrieved all 24 times. When removed, the next closest note made both models copy 1989 for protests that started in [2022](https://www.hrw.org/news/2023/01/26/china-free-white-paper-protesters). Always test the index with the right source missing. A nearest neighbor exists even when an answer does not.

## 3. Abliteration and reversible edits

**Where credit belongs.** [Arditi et al.](https://arxiv.org/abs/2406.11717) found a direction mediating refusal behavior in the models they examined. [p.e.w.’s Heretic](https://github.com/p-e-w/heretic) made model modification accessible through interchangeable scoring and modification methods. Its default scores include keyword-based refusal rate and KL divergence. Optuna searches settings using TPE. The project includes directional ablation and its own arbitrary-rank ablation. The [Heretic implementation](https://github.com/p-e-w/heretic/tree/master/src/heretic) is the reference for that software. Our small experiment uses independent code.

**How the edit works.** Take matched prompt pairs, read the hidden state at the last input position, average the paired differences and normalize the result to get a direction d. For a matrix W whose output joins the residual stream, the edited output is

```text
y = W x
edited y = y − s d (dᵀ y)
```

With a unit d and strength 0.6, the update subtracts 60% of that output’s component along d. It says nothing about the percentage of refusals removed. Store the change as two factors A = dᵀ W and B = −s d. Our [fitting code](free/free.py) writes these directly as a rank-one [PEFT adapter](https://huggingface.co/docs/peft/en/package_reference/lora). Ordinary LoRA learns the factors by gradient descent. This edit computes them from a contrast. At run time the same model can switch between W and W + BA.

**Limits.** A title contrast can encode subject matter as well as willingness to answer. [Concept Cones](https://arxiv.org/abs/2502.17420) describes several independent directions. A [recent preprint on off-target effects](https://arxiv.org/abs/2607.17427) probes decisions on questions that provoke no refusals. [Ko’s two-pair study](https://arxiv.org/abs/2610.29342) reports differences between scripts after refusal suppression. These are reasons to test, not assumptions that every model behaves identically. Our own year test is exploratory and has eight facts. A matched script comparison needs the same meaning and independent language review.

**What to build on top of Heretic.** A scorer can reward a correct, source-supported answer to a legitimate question, penalize adopting an unsupported claim and record the cost on ordinary tasks. Keep the individual scores visible. Compare an instruction, a zero adapter, a random direction of equal strength, our fitted direction and Heretic’s arbitrary-rank edit on identical inputs. Report gains and losses per question. If a random direction works just as well, the contrast has yet to earn its interpretation. If a prompt ties, ship the simpler default.

## One experiment that joins all three

The next high-value release is a **source-sensitive embedding and answer test**. [The working prototype](free/evidence.py) already runs on the CPU. Expand it with new human-authored material before training anything else.

1. Recruit two independent readers. Collect 30 new source families for a feasibility study. For each, include a direct fact, a plausible distractor about the same entity and a case without enough evidence. Include controversy and matched ordinary topics. Keep a separate calibration collection. Freeze the evaluation file’s digest before inference.
2. Ask the same question from memory, with the correct note, with a retrieved note and with the correct note removed. Keep instructions identical across evidence conditions, including an empty-context control. Translate only after the underlying fact has been checked. Randomize source order. Keep variants of one fact in the same split.
3. Grade retrieval and generation separately. Did search return supporting evidence? Given perfect evidence, did the model use it? Without support, did it invent an answer? Readers blind to the variant should distinguish refusal, factual error, formatting error and justified uncertainty. Preserve disagreements.
4. Compare the original with its strongest simple instruction and the frozen edit. Try a small embedding projection trained only on a separate development collection. Keep generation fixed when comparing retrieval. Then keep evidence fixed when comparing edits.
5. The primary outcome is a pair. Count a success only if the answer is right with support **and** the model withholds it without support. Report each half and losses on ordinary questions. Resample whole facts, grouping translations and paraphrases. Treat 30 facts as a pilot. Estimate a larger replication from the number of disagreements. Do not declare a general winner from this pilot.

### What to learn and fund first

| Learn by doing | Use now | Escalate when |
| --- | --- | --- |
| Dot products, linear projections and tensor shapes | On the CPU, reproduce [Free](free/README.md) and check that disabling it restores each generation | Move to a second architecture after identifying its residual writes |
| Reproducible inference and quantization | On the RTX 5070 Ti, replay the same prompt IDs with a fit-to-memory build, recording precision, template and peak memory | Rent only if a measured memory or throughput limit blocks the selected run |
| Multilingual evaluation | Use the [48 GB Mac mini’s Qwen4 baseline](compute/QWEN4.md) on the same public questions | [Qwen4’s hybrid architecture](https://huggingface.co/Qwen/Qwen4-35B-A3B) needs its own edit implementation and validation |
| Sampling, attribution and paired statistics | Have two independent readers write and audit new examples | Fund more examples if outcomes vary by topic or script |

For the next round, prioritize review time. An **illustrative** allowance of two readers × six hours × $30/hour is $360. Confirm actual rates and scope before spending. The runs reported here used existing CPU hardware. They incurred no rental or commercial API bill. See the [expansion plan](PLAN.md) for conditional compute estimates.

Release the adapter, evidence index, hashes, fitting examples, exact inputs, raw answers, source links, failures and a plain-language decision together. Users should be able to remove the edit, substitute their own library and find out whether the result still holds.
