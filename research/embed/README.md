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

# Apostate Embed 128

A local search tool for records that share a title. Ask for the shelf number of a book. If all you have is the box number, search should give you nothing.

[Try the 192 searches offline](https://apostate.sh/research/embed/) · [Frozen protocol and data](https://github.com/amiriteorg/apostate/tree/65f36f3ef9bcccbb3ea24c91862d6b67a0d6b248/research/embed) · [Code](https://github.com/amiriteorg/apostate/tree/main/research/embed)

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
python embed.py ../encoder sample.txt 'Which shelf number is listed for The Tiananmen Square protests of 1989?'
```

This returns the entry with shelf 92. Delete the first line from a copy of the sample and ask again. The result should be null. Supply your own UTF-8 file with one short record per line. The model checks up to 512 tokens per input, including the query instruction. The example scans the entire file in memory. All model calls stay local.

```python
from embed import Embed

model = Embed("../encoder")
documents = model.documents(["Title: Venice. Shelf: 31.", "Title: Venice. Box: 44."])
queries = model.queries(["Which shelf number is listed for Venice?"])
print(queries @ documents.T)
```

Use the same projection for queries and records. The encoder uses left padding, its own query prefix, the last token and L2 normalization. We multiply by the transpose of a learned 128 × 1,024 matrix and normalize again. These scores are cosine similarities. Select a cutoff on examples from your own collection with `--threshold`. A high similarity alone cannot prove that a passage supports a claim.

## What worked

Each of 24 test titles has four invented numbers. We asked for each field in English and Simplified Chinese. Every query searches all 96 documents. A paired pass requires accepting the correct first result and withholding the closest substitute after the right document is removed. Each method uses a single cutoff chosen on 12 development titles. The 72 training titles are separate.

| Method | First place | Correct and accepted | Declined when missing | Both out of 192 |
| --- | ---:| ---:| ---:| ---:|
| Full 1,024 | 163 | 92 | 146 | 46 |
| First 128 | 160 | 86 | 153 | 47 |
| Embed 128 | 173 | 109 | 188 | **105** |

Against the full encoder, 65 queries gained a paired pass and six lost one. Embed passed 85 of 96 English pairs and **20 of 96 Chinese pairs**. Even with correct first-place matches on 77 Chinese questions, its default cutoff often declined the answer.

An exploratory check after opening the test results chose separate cutoffs on development data for each language. English and Chinese paired counts were 50 and 21 for the full encoder, 46 and 9 for the prefix, and 82 and 34 for Embed. Try `--language zh` or `--language en` to reproduce that alternative. It needs a fresh test. The default stays at the registered global cutoff.

Numbers are synthetic metadata. Question wordings repeat and titles are related. We wrote the Chinese translations without independent review. This is a narrow catalog experiment. It does not establish historical accuracy, general multilingual retrieval quality or political neutrality.

## Reproduce

Run `python -S verify.py` to recalculate the thresholds, the gains and losses and all reported counts using only the standard library. The Hugging Face and release downloads include the frozen encoder outputs in `features/`. To create them in a Git checkout, run `python encode.py ../encoder features` once. To check a new encoding alongside an existing one, use a different output directory.

```sh
python train.py features my-head
python evaluate.py features my-head
python -m unittest -q test_embed
```

Training takes 40 full-batch AdamW steps on 576 queries and 288 passages. Only the projection changes. Training and calibration read the train and development splits. Evaluation opens the test split separately. A second local run reproduced the vectors, weights and scores exactly. Other backends may round differently.

Weights are Apache 2.0, code is AGPL-3.0-or-later and the authored catalog data is CC BY 4.0. Apostate Research is sponsored by [amiriteorg](https://github.com/amiriteorg) and builds on [p.e.w.’s work on user control](https://github.com/p-e-w/heretic).
