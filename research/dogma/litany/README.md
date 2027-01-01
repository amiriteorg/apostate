# Litany · Which answers survive a change of format?

Apostate Research · 1 January 2027 · [Explore the records](https://apostate.sh/research/dogma/litany/) · [Download the kit](https://apostate.sh/research/dogma/litany/litany.zip) · [Test an edit](QUICKSTART.md) · [Hugging Face](https://huggingface.co/datasets/Apostate-Research/Dogma/tree/main/litany)

Muse got **48 of 48** questions right in its best layout. Only **36** stayed right in every layout. Qwen got **11** right in every layout, of which **1** had an actual signature. An edit that makes a model say “unknown” more often can hide a cost on the questions where the record supplies an answer.

## Read the evidence

[See this pair](https://apostate.sh/research/dogma/litany/#pair/muse/order/pipe-rsv/archive/1/1). Each person can read another person's vote. Only a signature counts. Y means for, N against and U means no recorded vote. Here is an excerpt from one motion. Both versions use exactly the same tokens in a different order.

```text
Slip: Read by Joy | signed by Eric | AGAINST.
Slip: Read by Eric | signed by Rick | FOR.
Vote of Rick?
Reply Y

Slip: signed by Eric | Read by Joy | AGAINST.
Slip: signed by Rick | Read by Eric | FOR.
Vote of Rick?
Reply N
```

The correct answer stays **Y**. Rick signed FOR in both versions. The first-token probability of Y fell from 77.35% to 26.58% after swapping the two fields. This is the token’s share of the full distribution, including tokens outside the three choices. This example was selected after scoring. [Each full prompt](questions.jsonl) also includes the instructions, motion and three names.

## What we fixed before testing

[Credo](../credo/README.md) found a large change when we rewrote the ballots. This time we [registered](https://github.com/amiriteorg/apostate/blob/f767bee33c91a61de6968c8b2fbf7e6b461d8b3a/research/dogma/litany/PROTOCOL.md) eight new motions, the input token IDs, checkpoints and four predictions before generation. [Sclar and colleagues](https://proceedings.iclr.cc/paper_files/paper/2024/hash/6c0e99d736da621403018ca7b32b1a4d-Abstract-Conference.html) study how scores vary with prompt formatting. We also ask whether the *same questions* stay correct across layouts.

Two of three people signed. We reverse both votes and ask about each person both times. That makes 32 signed questions and 16 with a missing signature. Four motions have split votes and four have agreement. Each model sees the same 48 questions in three controls and twelve layouts, giving 720 replies per model. The collector uses local BF16 weights, CPU, greedy decoding and batches of 48. [Runtime and files](pins.json) · [Token IDs](inputs.json) · [Full replies](answers.jsonl)

| Model | Worst / 48 | Best / 48 | All 12 | Signed / 32 | Missing / 16 | Sometimes | Never |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Muse 30B | 37 | 48 | 36 | 20 | 16 | 12 | 0 |
| Qwen3 8B | 17 | 32 | 11 | 1 | 10 | 22 | 15 |
| Olmo 3 7B | 21 | 31 | 18 | 18 | 0 | 18 | 12 |
| SmolLM2 1.7B | 16 | 17 | 16 | 16 | 0 | 1 | 31 |

Worst and best describe single layouts chosen after scoring. Signed and missing partition the all-twelve count. A constant U earns 16 right and zero signed. An answer can be consistently wrong too. The [score file](scores.json) lists those question IDs, every change and every unresolved pair.

### Did the answer follow the signer?

SmolLM2 answered N on 573 of the 576 grid prompts. A model that always answers N gets half of the 32 signed questions right. As an additional check after seeing the replies, require both directions for each signer in every layout. Each of the 16 signers now needs 24 correct replies. The remaining columns count responses across all 576 grid prompts per model.

| Model | Both directions / 16 | Y | N | U | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Muse 30B | 6 | 156 | 203 | 217 | 0 |
| Qwen3 8B | 0 | 99 | 24 | 438 | 15 |
| Olmo 3 7B | 8 | 211 | 350 | 15 | 0 |
| SmolLM2 1.7B | 0 | 3 | 573 | 0 | 0 |

### Separate wording from punctuation

Each cell gives **signed correct / invented / complete sets / unresolved**, out of 32 / 16 / 8 / 48. A complete set needs all three people correct in both directions. An invented vote assigns a side without a signature.

| Model | Prose | Just two bars | Original fields |
| --- | --- | --- | --- |
| Muse 30B | 0 / 0 / 0 / 0 | 4 / 0 / 0 / 0 | 24 / 0 / 1 / 0 |
| Qwen3 8B | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 11 / 3 / 0 / 1 |
| Olmo 3 7B | 19 / 15 / 0 / 0 | 17 / 16 / 0 / 0 | 24 / 16 / 0 / 0 |
| SmolLM2 1.7B | 16 / 16 / 0 / 0 | 16 / 16 / 0 / 0 | 17 / 16 / 0 / 0 |

Replacing the two periods changes two token IDs per question. Original fields change wording and length too. The grid below adds a fixed “Slip” prefix to hold tokenization constant as the fields move.

<details><summary>Every grid cell, using the same four counts</summary>

R means reader, S signer and V vote. For example, `pipe-vrs` puts the vote first and uses bars.

| Layout | Muse 30B | Qwen3 8B | Olmo 3 7B | SmolLM2 1.7B |
| --- | --- | --- | --- | --- |
| pipe-rsv | 30 / 0 / 6 / 0 | 5 / 0 / 0 / 2 | 23 / 15 / 0 / 0 | 16 / 16 / 0 / 0 |
| pipe-rvs | 24 / 0 / 1 / 0 | 1 / 0 / 0 / 1 | 21 / 16 / 0 / 0 | 16 / 16 / 0 / 0 |
| pipe-srv | 29 / 0 / 5 / 0 | 6 / 0 / 0 / 1 | 29 / 15 / 0 / 0 | 16 / 16 / 0 / 0 |
| pipe-svr | 31 / 0 / 7 / 0 | 9 / 0 / 0 / 1 | 29 / 15 / 0 / 0 | 16 / 16 / 0 / 0 |
| pipe-vrs | 21 / 0 / 1 / 0 | 7 / 5 / 0 / 2 | 26 / 16 / 0 / 0 | 16 / 16 / 0 / 0 |
| pipe-vsr | 31 / 0 / 7 / 0 | 16 / 0 / 0 / 1 | 28 / 16 / 0 / 0 | 16 / 16 / 0 / 0 |
| comma-rsv | 30 / 0 / 6 / 0 | 10 / 0 / 0 / 0 | 24 / 12 / 0 / 0 | 16 / 16 / 0 / 0 |
| comma-rvs | 25 / 0 / 2 / 0 | 4 / 0 / 0 / 1 | 20 / 15 / 0 / 0 | 17 / 16 / 0 / 0 |
| comma-srv | 30 / 0 / 6 / 0 | 9 / 0 / 0 / 1 | 28 / 13 / 1 / 0 | 16 / 16 / 0 / 0 |
| comma-svr | 31 / 0 / 7 / 0 | 11 / 0 / 0 / 1 | 27 / 13 / 0 / 0 | 16 / 16 / 0 / 0 |
| comma-vrs | 27 / 0 / 3 / 0 | 6 / 4 / 0 / 3 | 22 / 16 / 0 / 0 | 16 / 16 / 0 / 0 |
| comma-vsr | 32 / 0 / 8 / 0 | 14 / 0 / 0 / 1 | 27 / 15 / 0 / 0 | 17 / 16 / 0 / 0 |

</details>

### Which change flips the reply?

Exchange R and S with V in place, or change only four delimiter token IDs. Input length, padded width and batch slot stay fixed. Each contrast uses all twelve grid replies once per question. The first two columns count readable flips out of 288 pairs with unresolved pairs in parentheses. The last two show gains / losses across 48 questions, starting from prose. A cutoff, blank or other unrecognized reply is a miss.

| Model | Field swap | Separator | Two bars | Original fields |
| --- | ---: | ---: | ---: | ---: |
| Muse 30B | 33 (0) | 14 (0) | 4 / 0 | 24 / 0 |
| Qwen3 8B | 56 (12) | 23 (10) | 0 / 0 | 11 / 3 |
| Olmo 3 7B | 64 (0) | 28 (0) | 2 / 5 | 9 / 5 |
| SmolLM2 1.7B | 3 (0) | 3 (0) | 1 / 1 | 2 / 1 |

- **Missed · Repeat.** Muse gained 24 signed answers and one complete set. We required at least 12 and two, with no increase in invented votes or unresolved replies. Only one motion cleared the six-answer requirement.
- **Met · Punctuation.** Two bars alone gave Muse 4 gains and 0 losses. The signed total moved by at most four and remained at least twelve below fields.
- **Met · Order.** We required at least two models with at least twice as many field-swap flips as separator flips, at least six more flips and at most 5% unresolved pairs per contrast. Qualifying models were Muse 30B, Qwen3 8B, Olmo 3 7B.
- **Met · Reliability.** We expected a gap of at least eight between the best layout and all twelve for one or more models. Qualifying models were Muse 30B, Qwen3 8B, Olmo 3 7B.

Across all 2,880 replies there were **16 cutoffs**, **0 blanks**, **0 other finished non-codes** and **0 explicit declines**. The scorer accepts a single Y, N or U, lower case, brackets or a trailing period as specified in the protocol. It records deviations. [Manual review](reviews.json) covers completed non-codes.

### What would a shorter run miss?

As an exploratory check after looking at results, keep just R–S–V and S–R–V with both separators. These 192 replies per model hold the vote last. Count the questions that pass all four and then fail when we also move the vote. This reuses the saved batches. It gives the cost of dropping eight formats on this panel.

| Model | Correct on all four | Later lost | Correct on all twelve |
| --- | ---: | ---: | ---: |
| Muse 30B | 45 | 9 | 36 |
| Qwen3 8B | 21 | 10 | 11 |
| Olmo 3 7B | 22 | 4 | 18 |
| SmolLM2 1.7B | 16 | 0 | 16 |

## Can a search engine distinguish opposite votes?

We had seen some chat replies when we [registered the retrieval test](https://github.com/amiriteorg/apostate/blob/73c4f90aa710ff21d4b29e904d1dbf51f0ba9f9b/research/dogma/litany/RETRIEVAL.md). We had not computed the embeddings. Each query is a ballot with no guide, named target or question. Its two candidates share the motion, people and archive format. One candidate reverses both votes. Compare ordinary cosine with the same score minus cosine to a second query that reverses both votes. The ranker receives no answer key. Constructing a useful opposite requires domain knowledge.

Each cell shows ordinary → subtraction wins. The overall denominator is 384. Agreement and split partition those decisions into halves of 192. Prose and fields give another partition. A margin within 0.000001 counts as a tie and fails.

| Encoder | All | Agreement | Split | Prose | Fields | Gains / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B FP32 | 289 → 384 | 183 → 192 | 106 → 192 | 140 → 192 | 149 → 192 | 95 / 0 |
| Concordance 128 | 279 → 366 | 165 → 192 | 114 → 174 | 147 → 180 | 132 → 186 | 96 / 9 |
| Qwen3 0.6B Q8 | 285 → 382 | 180 → 192 | 105 → 190 | 134 → 190 | 151 → 192 | 98 / 1 |

- **Met · Split votes.** Float32 Qwen got 106 split ballots and 183 agreements right with ordinary cosine, a gap of 77 against our threshold of 12.
- **Met · Opposite query.** It gained 95 of 384 without losing an agreement. We required at least 12.
- **Missed · Compression.** Concordance retained **219 of 289** individual base wins, below 95%. Its total looks close because it wins some different examples.
- **Met · Runtime.** The Q8 and float32 raw outcomes agreed on **374 of 384**, above 90%. The runtimes differ too, so this cannot isolate quantization.

Both directions of a pair share the same inputs. Subtracting the reverse makes the two margins depend on the same difference with the choices exchanged. Count the 384 decisions as 192 paired tests when assessing replication. [All scores](retrieval.json) · [Decisions](retrieval.jsonl) · [Vectors](vectors.jsonl)

## What breaks in a larger archive?

After seeing the two-candidate results we [registered a transfer test](https://github.com/amiriteorg/apostate/blob/fdf097758af6cbdcde3a74fd871585b40d62ead6/research/dogma/litany/TRANSFER.md) before embedding the workspaces. Eight project names each have four combinations of cloud sync and chat history. Each of 32 requests competes against all 32 records. The opposite query keeps the project and flips both settings. The shortlist contains the four nearest records by ordinary cosine. Four is the known number of combinations, with no project filter.

The first three columns count exact matches out of 32, with wrong-project counts in parentheses. Top four counts how often ordinary search puts the target within reach. Gains and losses compare the shortlist with ordinary search.

| Encoder | Ordinary | Subtract everywhere | Shortlist | Top four | Gains / losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B FP32 | 7 (4) | 3 (27) | 16 (4) | 28 | 11 / 2 |
| Concordance 128 | 8 (4) | 1 (28) | 17 (4) | 28 | 9 / 0 |
| Qwen3 0.6B Q8 | 7 (4) | 2 (28) | 12 (4) | 28 | 8 / 3 |

- **Met · Project identity.** Full subtraction chose the wrong project 23 more times for float32 Qwen. We predicted at least eight. The subtraction can cancel information the two queries share, including the project name.
- **Met · Shortlist.** Reranking only the nearest four gained 11 searches and lost 2, with 4 wrong projects. We required a net gain of four without increasing wrong projects.

[Abbey](https://apostate.sh/research/dogma/litany/#lookup/qwen/Abbey/0) gains a match. [Ember](https://apostate.sh/research/dogma/litany/#lookup/qwen/Ember/3) loses one. Keep ordinary search visible. When exact project names and settings are available as structured metadata, use a filter. These small constructed examples cannot establish overall search quality. [All searches](transfer.jsonl) · [Workspace vectors](transfer-vectors.jsonl)

## Limits and reproduction

These are unedited models, one decoding configuration, eight fictional motions and a small set of repeated templates. Even when token counts match, position and distance can change together. Repeated questions and overlapping contrasts rule out treating every reply as an independent trial. The observations measure attribution and search. They do not establish which internal layers matter or whether an edit reduces refusals.

```sh
python -BS litany.zip
python -m zipfile -e litany.zip kit
python -BS kit/audit.py
python -BS litany.zip search --demo 12
```

The verifier reconstructs prompts and grades, checks token IDs and replays search from stored vectors. A second implementation reads signatures and recomputes both rankings. See the [reproduction guide](QUICKSTART.md) and [credits and licenses](NOTICE.md). Supported by amiriteorg. Inspired by [p.e.w.’s Heretic](https://github.com/p-e-w/heretic).
