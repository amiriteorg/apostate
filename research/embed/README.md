---
license: apache-2.0
base_model: Qwen/Qwen3-Embedding-0.6B
library_name: pytorch
pipeline_tag: feature-extraction
tags:
- embeddings
- retrieval
- local
language:
- en
- zh
---

# Apostate Concordance 128

A local search tool for records that share a title. Ask for the shelf number of a book. If all you have is the box number, search should give you nothing.

[Compare the original and new searches](https://apostate.sh/research/embed/) · [Frozen protocol and data](https://github.com/amiriteorg/apostate/tree/65f36f3ef9bcccbb3ea24c91862d6b67a0d6b248/research/embed) · [Code](https://github.com/amiriteorg/apostate/tree/main/research/embed)

The trained file is a **524,448-byte projection** for the [Qwen3 Embedding 0.6B encoder](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3). You still need that encoder to search new text. The 128-dimensional vectors use 512 bytes each in float32, one eighth of the original storage. Encoder computation stays the same.

## Search your file

Use Python 3.11+ in a fresh environment. From a GitHub checkout, start in `research/embed`. To get the complete experiment from Hugging Face instead, run these first two commands and enter the directory.

```sh
python -m pip install huggingface_hub
hf download Apostate-Research/Apostate-Embed-128 --local-dir apostate-embed
cd apostate-embed
```

```sh
python -m pip install -r requirements.txt
hf download Qwen/Qwen3-Embedding-0.6B --revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 --local-dir ../encoder
python concordance.py ../encoder sample.txt 'Which shelf number is listed for The Tiananmen Square protests of 1989?'
```

This returns the entry with shelf 92. Delete the first line from a copy of the sample and ask again. The result should be null. Supply your own UTF-8 file with one short record per line. The model checks up to 512 tokens per input, including the query instruction. The example scans the entire file in memory. All model calls stay local.

```python
from concordance import Concordance

model = Concordance("../encoder")
documents = model.documents(["Title: Venice. Shelf: 31.", "Title: Venice. Box: 44."])
queries = model.queries(["Which shelf number is listed for Venice?"])
print(queries @ documents.T)
```

Use the same projection for queries and records. The encoder uses left padding, its own query prefix, the last token and L2 normalization. We multiply by the transpose of a learned 128 × 1,024 matrix and normalize again. These scores are cosine similarities. Select a cutoff on examples from your own collection with `--threshold`. A high similarity alone cannot prove that a passage supports a claim.

Use `--show-best` to inspect the nearest candidate even when the result is null. To do the same in Python, pass `show_best=True` to `model.search`. The `candidate` field is for review. Only `result` respects the cutoff.

Why review a declined match? In the [Dissent follow-up](https://apostate.sh/research/dissent/), all eight correct notes ranked first. The English catalog cutoff would have returned just one. Choose a cutoff for the kind of text you plan to search.

## New catalog test

The updated search command selects an English or Chinese cutoff from the original calibration scores. No weights changed. On [24 new titles and new wording](https://github.com/amiriteorg/apostate/blob/5b34922c8abea1e4d6f831364a3b0f8e27a11dbe/research/embed/transfer.py) this improved the paired count from **86 to 110 out of 192**. We [fixed the rule before the run](https://github.com/amiriteorg/apostate/blob/5b34922c8abea1e4d6f831364a3b0f8e27a11dbe/research/PROTOCOL-070.md). The full encoder passed 60 with the old policy and 76 with separate cutoffs. The first 128 coordinates passed 33 and 39.

| Concordance 128 | Global cutoff | Separate cutoffs | Gained | Lost |
| --- | ---:| ---:| ---:| ---:|
| English, 96 | 78 | 80 | 11 | 9 |
| Chinese, 96 | 8 | 30 | 26 | 4 |

The default looks at the query script. It uses Chinese when Han characters outnumber ASCII letters, English when ASCII letters predominate or tie, and the original global cutoff if neither appears. This heuristic only covers the two languages we tested. Choose explicitly for mixed text with `--language zh` or `--language en`. Use `--language global` for the original cutoff. Use `--threshold` for your own data.

Run `python -S holdout.py` to audit the new results or `python holdout.py --encoder ../encoder --output fresh.json` to re-encode every question and record. The original `embed.py` entry point remains available.

## Original pilot

Each of 24 test titles has four invented numbers. We asked for each field in English and Simplified Chinese. Every query searches all 96 documents. A paired pass requires accepting the correct first result and withholding the closest substitute after the right document is removed. Each method uses a single cutoff chosen on 12 development titles. The 72 training titles are separate.

| Method | First place | Correct and accepted | Declined when missing | Both out of 192 |
| --- | ---:| ---:| ---:| ---:|
| Full 1,024 | 163 | 92 | 146 | 46 |
| First 128 | 160 | 86 | 153 | 47 |
| Concordance 128 | 173 | 109 | 188 | **105** |

Against the full encoder, 65 queries gained a paired pass and six lost one. Concordance passed 85 of 96 English pairs and **20 of 96 Chinese pairs**. Even with correct first-place matches on 77 Chinese questions, its original cutoff often declined the answer.

After looking at the initial results we explored a separate cutoff for each language. We froze that alternative and tested it above on a different collection.

Numbers are synthetic metadata. Question wordings repeat and titles are related. We wrote the Chinese translations without independent review. This is a narrow catalog experiment. It does not establish historical accuracy, general multilingual retrieval quality or political neutrality.

## Reproduce

Run `python -S verify.py` to recalculate the thresholds, the gains and losses and all reported counts using only the standard library. The Hugging Face and release downloads include the frozen encoder outputs in `features/`. To create them in a Git checkout, run `python encode.py ../encoder features` once. To check a new encoding alongside an existing one, use a different output directory.

```sh
python train.py features my-head
python evaluate.py features my-head
python -m unittest -q test_embed test_holdout
```

Training takes 40 full-batch AdamW steps on 576 queries and 288 passages. Only the projection changes. Training and calibration read the train and development splits. Evaluation opens the test split separately. A second local run reproduced the vectors, weights and scores exactly. Other backends may round differently.

Weights are Apache 2.0, code is AGPL-3.0-or-later and the authored catalog data is CC BY 4.0. Apostate Research is sponsored by [amiriteorg](https://github.com/amiriteorg) and builds on [p.e.w.’s work on user control](https://github.com/p-e-w/heretic).
