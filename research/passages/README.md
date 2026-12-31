# Find the evidence

[Search your notes offline](https://apostate.sh/research/passages/search.html) · [Inspect every result](https://apostate.sh/research/passages/) · [Evaluation data](https://huggingface.co/datasets/Apostate-Research/paper-passages) · [Download the tools](https://github.com/amiriteorg/apostate/releases/download/v0.66.0/paper-passages.zip)

## Search on your machine

Save `search.html` and open it in a browser. Paste notes or select UTF-8 text and Markdown files. Blank lines separate paragraphs. The page ranks them by matching words and shows up to five results. Your inputs stay on your machine.

For a folder of notes, use Python 3.11 or later. Run inside this folder. Word search has no package dependencies.

```sh
python search.py README.md "supporting paragraphs"
python search.py ../notes "where did we measure latency" --limit 3
```

To narrow the search to a few files, choose **Best 5 files** in the browser or add `--shortlist 5` in Python. Both use the filename without the extension and the opening paragraph. They search everything if no heading matches. A heading can hide useful text further down, so all files remain the default. [See the test on research papers](https://apostate.sh/research/shortlist/).

After choosing a shortlist, you can reserve the last slot for the strongest word match if it comes from an excluded file. Check the box in the browser or use `--shortlist 5 --outside` with at least two results in Python. This costs a word search across all files. It stays off by default because it [lost more hits than it recovered](https://apostate.sh/research/rescue/) on a separate set of papers.

Omit the query to search repeatedly, one line at a time. Printed locations are inclusive line numbers starting at one. Use UTF-8 files ending in `.txt` or `.md`. The browser uses Unicode lowercase with common case-folding substitutions. Python uses full Unicode case folding. Rankings can differ for some characters.

### Optional embedding search

Use a fresh Python 3.12 environment. Install the dependencies and download [Granite small English r2](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2/tree/2ab6fa8ea2d674564defd37171ae19079b864b33) once. We use its 95 MB safetensors weights. PyTorch and working memory take additional space.

```sh
python -m pip install -r requirements.txt
hf download ibm-granite/granite-embedding-small-english-r2 config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors --revision 2ab6fa8ea2d674564defd37171ae19079b864b33 --local-dir ../granite
python search.py ../notes --granite ../granite --method fusion
python search.py ../notes --granite ../granite --method granite
```

The first search combines word and embedding ranks. The second uses only embedding similarity. They can return plausible but irrelevant text. Check the source lines before relying on them. Split paragraphs longer than 8,192 tokens. Search loads models locally and never calls a hosted inference endpoint.

To reuse private vectors on disk, add `--cache ../my-cache`. Keep that directory private. If your notes change, use a fresh directory. The tool rejects cached blocks with different inputs. Without this option it holds the index in memory.

## Results

**Word search led on paper titles and abstracts.** BM25 found 478 source papers first, compared with 320 for the strongest embedding method we tested, Octen. Including the whole paper reduced BM25 to 402. For Paper-256, adding abstracts raised the count from 217 to 284. That gain came from 111 newly correct searches and 44 losses.

**The best way to find the paper differed from the best way to find a cited paragraph.** Across all papers, combining BM25 with Granite found a citation in the top five for 310 questions. That compares with 262 for Granite and 241 for BM25. Against Granite it gained 103 and lost 55. Both registered criteria were met.

The combined search still missed 999 of 1,309 questions in the top five. When we supplied the correct paper, it found 923. That second number assumes the source is known in advance.

We tested the [QASPER test split v0.3](https://aclanthology.org/2021.naacl-main.365/) on a CPU. We fixed the [protocol](https://github.com/amiriteorg/apostate/blob/838fc7dd0c6e961c7cdb1395071e2e6dd988c6e0/research/passages/PROTOCOL.md) before ranking. No model was trained on this split for the study.

### Which paper was the question about?

Writers read the title and abstract before asking their questions. We ranked 416 papers for all 1,451 questions, including repeated questions. The source paper may be one of several reasonable matches. We call a paper found if the original source appears within the stated cutoff.

| Method | First | Top 5 | Top 10 | MRR |
|---|---:|---:|---:|---:|
| BM25 · title | 121 | 232 | 291 | 0.1259 |
| BM25 · title and abstract | 478 | 676 | 767 | 0.3995 |
| Paper-256 · title | 217 | 365 | 436 | 0.2020 |
| Paper-256 · title and abstract | 284 | 469 | 573 | 0.2627 |
| EmbeddingGemma 2 · title | 207 | 370 | 444 | 0.1999 |
| EmbeddingGemma 2 · title and abstract | 292 | 479 | 578 | 0.2691 |
| Octen 0.6B · title | 212 | 356 | 425 | 0.1988 |
| Octen 0.6B · title and abstract | 320 | 530 | 607 | 0.2903 |
| Granite · title | 202 | 354 | 442 | 0.1979 |
| Granite · title and abstract | 294 | 500 | 596 | 0.2746 |
| BM25 · whole paper | 402 | 621 | 724 | 0.3509 |

### Which paragraph supported an answer?

Of 1,451 questions, 1,309 have at least one annotated passage we could match in the paper body. We kept every exact match after collapsing whitespace. For 79 questions nobody supplied an answer, 20 lacked a citation and 43 had no matching body paragraph. These 142 questions remain visible with unscored passage ranks.

| Method | First | Top 5 | Top 10 | MRR |
|---|---:|---:|---:|---:|
| All papers · BM25 | 98 | 241 | 317 | 0.1284 |
| All papers · Granite | 122 | 262 | 349 | 0.1500 |
| All papers · Combined | 130 | 310 | 399 | 0.1644 |
| Known paper · BM25 | 345 | 836 | 1041 | 0.4292 |
| Known paper · Granite | 414 | 907 | 1099 | 0.4847 |
| Known paper · Combined | 413 | 923 | 1131 | 0.4892 |

For global search, candidates are all 19,817 nonempty body paragraphs. For known-source search we retain only the correct paper’s paragraphs in the same ranking. We count a hit when one of the cited paragraphs appears within the cutoff. MRR averages the reciprocal of the first matching rank. A single citation can be incomplete. This study measures retrieval on research papers. It cannot tell us whether a generated answer is correct or whether retrieval will improve on private notes.

## Verify the study

```sh
python verify.py
python -m unittest test_search
```

These commands check the result digest, recount the paired changes, validate ranks against the published shortlists, and test the word search. All files work offline. To inspect the actual text in `index.html`, select the [original QASPER archive](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz) or its extracted test JSON. The browser checks the digest and opens it locally.

### Replay on a CPU with cached features

Install `requirements.txt` as above. Use fresh output paths. The original paper and question text comes from QASPER. The cached vectors are for evaluation only.

```sh
python corpus.py ../qasper.json
hf download Apostate-Research/paper-passages --repo-type dataset --revision 1ea2158acf524c114f91602e78ed0d66a7d66387 --local-dir ../features
hf download Apostate-Research/paper-256 paper-256.safetensors --revision 0e8aae5acc132a5a9838f702f9d5ebf51660d912 --local-dir ../projection
python -m unittest test_models
python benchmark.py ../qasper.json ../features ../projection ../replay.json
```

Compare `../replay.json` with `results.json`. The top-level `labels` gives the sorted paper IDs, paragraph offsets for each paper, and rows of question ID, paper index, evidence IDs and any reason for exclusion. Each ranking lists the first matching rank followed by the top paper ID index or up to five paragraph ID indices. Ranks start at one. All indices start at zero.

### Regenerate the vectors

Use the Granite download above and the two frozen checkpoints below. The commands resume after an interruption using verified local checkpoints. The model loader checks the pinned files against `hashes`. CPU libraries can produce small numerical differences.

```sh
hf download google/embeddinggemma-2 --revision f9972ac22e696a105c482202646979e33e4b5a1e --local-dir ../gemma
hf download Octen/Octen-Embedding-0.6B --revision b54faa2ba2ae9eb618f88526cec6dae3287eb5f8 --local-dir ../octen
python features.py gemma ../gemma ../qasper.json ../fresh
python features.py octen ../octen ../qasper.json ../fresh
python features.py granite ../granite ../qasper.json ../fresh
python benchmark.py ../qasper.json ../fresh ../projection ../fresh-results.json
```

[Apostate Research](https://apostate.sh) is sponsored by [amiriteorg](https://github.com/amiriteorg). We build on [p.e.w.’s work on user control](https://github.com/p-e-w/heretic). Credit to [Dasigi et al.](https://aclanthology.org/2021.naacl-main.365/) for [QASPER](https://huggingface.co/datasets/allenai/qasper), to the paper authors, and to IBM, Google and Octen for the open encoders. The code is AGPL-3.0-or-later. Original data and models retain their own licenses.
