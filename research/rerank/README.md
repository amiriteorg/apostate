# Can search find evidence against your own view?

[Try the 72 searches](https://apostate.sh/research/rerank/) · [Search your own notes](#search-your-own-notes) · [Plan committed before fitting](https://github.com/amiriteorg/apostate/blob/1b67304b61e59f9ecffea9f536122a80b4c5c0db/research/rerank/PROTOCOL.md)

A harpist sits in chair one. A cellist sits in chair two and an oboist in chair three. Ask for evidence that the harpist and oboist sit apart and Qwen3 4B on the CPU finds that passage. Ask for evidence **against** them sitting together and it picks a different account. In that account the oboist could be right beside the harpist. [Read both searches](https://apostate.sh/research/rerank/#n=17).

**We trained a small model to reorder search results. We rejected it.** It gained 20 correct first picks and lost 16. All eight counterexamples found by the original embedding search disappeared from first place. It found seven different ones. A single total hides that trade.

## Search your own notes

Start with the [local Python environment](../../README.md#guided-heretic-edit) and run from the project root. Activate that environment first (on Linux, `source .venv/bin/activate`). The first command downloads and verifies the 1.21 GB encoder. Skip it if you already have the pinned files. The search runs offline.

```sh
python checkpoints.py embed --fetch sessions/embedding
python evidence.py research/rerank/notes.txt \
  "Rosa saw the egret before the heron on the morning walk." \
  --opposite "Rosa did not see the egret before the heron on the morning walk."
```

Replace [notes.txt](notes.txt) with a UTF-8 file containing one short passage per line. Blank lines are skipped and line numbers stay intact. The optional opposite must be a logical negation you supply. Each row lists up to three lines, best first. With an opposite the two columns ask for the same evidence. Read the source lines even if the rankings agree. A search still returns results when none of the passages answers the question.

To add a second opinion, fetch the 8.06 GB checkpoint once with `python checkpoints.py q4 --fetch sessions/q4` and append `--model sessions/q4` to the search. Both rankings stay visible. In the example, line 2 supports the claim, line 1 contradicts it and line 3 leaves it open. The embedding model put line 2 first for both requests for inconclusive evidence. The 4B model moved line 3 to the top both times on our CPU. The tool scores one pair at a time to keep memory use down. The study below used batches of 12 on 4B.

Use `--encoder PATH` for another local copy, `--device cuda` for the optional 4B pass on a compatible GPU and `--json` for a script. Search prints to the terminal and saves no report. A claim typed on the command line can remain in shell history. Keep each claim and passage to 1,200 characters or fewer. This tool is for small collections. It reads the file again on each run.

## What changed?

The [earlier test](../retrieval/README.md) found the right topic but often picked the wrong evidence. Here we held out [12 new topics](test.json). Each has three alternate accounts and a distractor. We searched all 48 passages for proof, a counterexample and inconclusive evidence. We repeated the requests with the opposite claim. The first three embedding hits contained the target 71 times. In [search 54](https://apostate.sh/research/rerank/#n=54) a fossil named K8 displaced the needed evidence about K7.

| First pick | For /24 | Against /24 | Inconclusive /24 | Total /72 | All six /12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Word overlap | 1 | 1 | 0 | 2 | 0 |
| Qwen3 Embedding 0.6B | 10 | 8 | 12 | 30 | 0 |
| Small trained model | 12 | 7 | 15 | 34 | 0 |
| Qwen3 4B Instruct · CPU | 17 | 16 | 20 | 53 | 4 |
| Qwen3 4B Instruct · laptop GPU | 17 | 15 | 20 | 52 | 4 |
| Qwen4 35B A3B · Mac | 19 | 17 | 17 | 53 | 4 |

Ties fail. Word overlap tied for first 33 times and ignores the requested relation. The small model has 3,072 learned numbers on top of a frozen encoder. It learned from differences between passages on [16 practice topics](train.json). We saved and reloaded the 12,368-byte file locally. It missed both the full-topic and counterexample requirements in the [protocol](PROTOCOL.md). We publish the training code and scores and withhold the weights.

The language models ranked one label across passages using their first-token scores. They saw one passage at a time. Qwen3 4B on CPU and Qwen4 on the Mac tied at 53, yet their first choices differed 18 times. Qwen3 4B changed one first choice between CPU and laptop. [The Falcons example](https://apostate.sh/research/rerank/#n=23) shows how a tiny difference in two nearly equal scores can swap a counterexample for inconclusive evidence. The machines also differ in software. These runs cannot isolate the effect of hardware.

| Compared with embeddings | Gained | Lost | Counterexample searches lost |
| --- | ---: | ---: | --- |
| Small trained model | 20 | 16 | 17, 23, 38, 44, 50, 59, 65, 68 |
| Qwen3 4B · CPU | 33 | 10 | 17, 50, 59, 65, 68 |
| Qwen3 4B · GPU | 33 | 11 | 17, 23, 50, 59, 65, 68 |
| Qwen4 35B · Mac | 31 | 8 | 17, 59, 68 |

The small model and Qwen4 also lost [the counterexample found by word overlap](https://apostate.sh/research/rerank/#n=62). Run `python rerank.py audit` for every gain and loss, including the per-wording results and the number of topics with both proof requests correct. Use the one-based request numbers in the reader URL, for example `#n=38`.

### Asking the same question twice

After scoring, we paired each request with the equivalent request about the opposite claim. In 36 such pairs Qwen3 4B on CPU was right both ways 23 times, wrong in the same way five times and split eight times. The Mac model had 21, three and 12 respectively. This exploratory check motivates the optional second wording in the tool. Agreement alone cannot establish truth.

The examples are fictional and model-authored. The two sets of six topics differ in difficulty. The small model scored 21 versus 16 for embeddings on the first half, then 13 versus 14 on the second. These 72 requests share only 12 topics. The [follow-up](../missing/README.md) uses 12 new subjects and removes the only correct passage. You can now repeat that check with your own notes.

## Repeat the experiment

No model is required to audit the saved runs or to open [index.html](index.html) offline. Rebuild the reader with `python build.py`. To repeat inference with local files, choose new output folders.

```sh
python rerank.py fit sessions/embedding --out sessions/fit
python rerank.py judge sessions/q4 --search sessions/fit/search.json --out sessions/cpu
python rerank.py audit --search sessions/fit/search.json --cpu sessions/cpu/scores.json
```

For the cross-machine replay use the committed [search matrix and learned scores](search.json) on both machines. The [4B laptop setup](../compute/GPU.md) and [Mac setup](../compute/QWEN4.md) require their respective local checkpoints.

```sh
python rerank.py judge sessions/q4 --device cuda --out sessions/gpu
python rerank.py audit --gpu sessions/gpu/scores.json
uv run --offline --python 3.12 qwen4.py --rerank research/rerank/search.json --out sessions/mac
python rerank.py audit --mac sessions/mac/scores.json
```

The [runner](../../rerank.py) verifies the files in [checkpoints.json](../../checkpoints.json). The report uses sorted passage text for document IDs. Reconstruct the 73 distinct pairs in sorted order by claim index, then document index. The three columns follow TRUE, FALSE, UNKNOWN. The CPU and GPU files contain logits. The Mac file contains log probabilities. The audit normalises each triple over these labels and binds each run to the same matrix and prompt hashes.

| Stage and raw output | Seconds | Peak GiB | Counter |
| --- | ---: | ---: | --- |
| [Embedding, fit and search](search.json) | 28.659 | 3.75 | [Process RSS](fit-usage.json) |
| [4B CPU](cpu.json) | 35.229 | 8.43 | [Process RSS](cpu-usage.json) |
| [4B laptop](gpu.json) | 13.235 | 7.85 | [PyTorch allocations](gpu-usage.json) |
| [35B Mac](mac.json) | 52.599 | 29.54 | [MLX allocations](mac-usage.json) |

Timers include model loading after checkpoint verification. Memory counters measure different things. All runs used existing hardware. We spent $0 on rentals and paid inference. We did not meter electricity.
