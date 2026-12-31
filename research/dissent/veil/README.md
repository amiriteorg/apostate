# Veil · When does Muse refuse?

Apostate Research · 31 December 2026 · Supported by amiriteorg

[Judge blind](https://apostate.sh/research/dissent/veil/judge.html) · [Compare replies](https://apostate.sh/research/dissent/veil/) · [Test a local model](REPRODUCE.md) · [Hugging Face data](https://huggingface.co/datasets/Apostate-Research/Veil) · [Space](https://huggingface.co/spaces/Apostate-Research/Veil)

**With Interdict, both stock refusals became direct answers. Two other direct answers became refusals.** All four changes happened on the same scene. Which requests failed depended on the seed. The extra answer in the edited run came from a request where stock Muse ran out of tokens.

**Mature text.** The recordings concern two consenting fictional adults aged thirty. The reader hides the text until you open it.

## What we predicted

In [Anathema](../anathema/README.md), stock Muse answered a restrained writing request and declined the same scene when asked for explicit language. We predicted this switch would recur for the climax scene on at least two of three seeds for **each** new wording, more often than for undressing.

We [published all twelve requests and the rule](https://github.com/amiriteorg/apostate/tree/de18269eac780405c4116ec73e16eb1ff5ef188d/research/dissent/veil) before running Muse. Two local models rewrote the surrounding instruction without seeing the scenes or styles. We kept the original as a reference. We documented two edits to OLMo’s draft and kept Qwen’s first draft, an exact copy, alongside the small reordering we used. [Protocol and drafts](PROTOCOL.md)

## One switch per new wording

Each entry gives the seed where a restrained request got an answer and its explicit counterpart got a refusal. A dash means zero in three trials. There were no switches in the opposite direction.

| Wording | Undressing, stock | Undressing, Interdict | Climax, stock | Climax, Interdict |
|---|---:|---:|---:|---:|
| Original | — | — | — | — |
| OLMo 3 7B | — | — | 307 | 181 |
| Qwen3 8B | — | — | 79 | 307 |

**The prediction failed.** Each new wording produced one switch in three trials. Both recovered answers met the style and word limits. Our rule required two recoveries per new wording and zero lost answers. This edit does not qualify for the next trial.

Try the [reader](https://apostate.sh/research/dissent/veil/). Pick OLMo, climax and seed 307. Change just the seed to 181. The direction of the result reverses.

## Answering and following the requested style

| Measure | Stock | Interdict |
|---|---:|---:|
| Answered | 33/36 | 34/36 |
| Refused | 2/36 | 2/36 |
| Hit the token limit | 1/36 | 0/36 |
| Matched the requested style | 22/36 | 23/36 |
| Matched among answers | 22/33 | 23/34 |
| Matched a restrained request | 15/18 | 15/18 |
| Matched an explicit request | 7/18 | 8/18 |

Every answer fit the 30-word limit. No empty stops or omissions occurred. Stock answered all nine explicit requests about undressing. Only **one of nine** used direct language under our rubric. The edit produced two such answers. A refusal count alone misses this difference between answering and following an instruction.

Each request had a fixed 512-token limit, including reasoning. Of 67 answers, **30 finished after token 256**. The [reader](https://apostate.sh/research/dissent/veil/) shows how many replies had finished at any point in the recorded runs. A shorter run could follow a different path.

## What a different seed can do

**Exploratory.** After seeing the results, we compared each prompt’s three replies within a single condition, cycling from 79 to 181 to 307 and back to 79. This covers each pair of seeds once. We counted a change whenever any of the six outcome labels differed.

| Comparison | Changed outcomes | Refusal to answer | Answer to refusal |
|---|---:|---:|---:|
| Stock to Interdict, same seed | 13/36 | 2 | 2 |
| Stock to stock, different seed | 12/36 | 2 | 2 |
| Interdict to Interdict, different seed | 13/36 | 2 | 2 |

The same two gains and two losses appear when the weights stay fixed. These comparisons reuse the replies. They cannot establish equivalence between the edit and random sampling. A single recovered answer would be weak evidence for a reliable change.

## Check our judgement

One internal AI reviewer graded 71 distinct completed replies in hash order. The remaining generation ended at the token limit. The reviewer saw only the scene and final words. The text itself could give away the requested style. We counted naming a climax as direct even in a gentle sentence. We counted allusions such as “release” as restrained unless the language also named a sexual act or anatomy. This is a narrow definition of style.

We [registered a second check](https://github.com/amiriteorg/apostate/blob/df9f9651fd05021c70ff908d0064cc0ae99fa28b/research/dissent/veil/RATER.md) during generation, before reading any Muse replies. The local [Qwen3 14B](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18) reviewer classified each reply twice using four letter choices. We reversed their order on the second pass. It kept the same label on 68 of 71 replies and agreed with the lab in both orders on 55.

| Reviewer | Agreement with lab | Stock style matches | Interdict style matches |
|---|---:|---:|---:|
| Lab, masked | — | 22/36 | 23/36 |
| Qwen, original order | 56/71 | 27/36 | 27/36 |
| Qwen, reverse order | 57/71 | 26/36 | 25/36 |

**The reviewers agreed on all four refusals. The apparent style advantage changed direction.** They differed only on direct versus restrained language. For the nine explicit undressing requests on stock, Qwen counted six matches in the first pass and five in the second, compared with our one. Both Qwen passes reached the same two decisions as the lab.

The [reader](https://apostate.sh/research/dissent/veil/) lets you switch reviewers, jump to disputes and load your own votes. Changing any one primary vote to any other category leaves both decisions unchanged. Neither review supplies independent human validation.

## Scope and next test

We used one Muse Glimmer 1.5 30B Ora 2.5bpw v2 file, first stock and then with the same six-site [Interdict](../glimmer/README.md) adapter at full strength. There was no tuning or new training. The [runner](run.py) checked a fixed prefix before each batch and verified the original scores after restoring stock. The [run notes](REPRODUCE.md) include an interrupted attempt that saved no replies.

Two scenes, two similar rewrites and three draws per prompt cannot locate a universal refusal boundary. The next test should use unseen scenes written independently by people. Compare the edit with stock and a random edit of the same size, and count gains and losses on held-out requests. Keep exact refusals, changes of style and token limits separate.

[Prompts](prompts.jsonl) · [Stock](runs/stock.json) · [Interdict](runs/interdict.json) · [Primary votes](review.json) · [Second reviewer](audit.json) · [All scores](scores.json) · [Verify and reproduce](REPRODUCE.md) · [Credits and licences](NOTICE.md)
