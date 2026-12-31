---
license: apache-2.0
base_model: Qwen/Qwen3-Embedding-0.6B
base_model_relation: finetune
library_name: sentence-transformers
pipeline_tag: feature-extraction
datasets:
- Apostate-Research/concordance-sources
tags:
- sentence-similarity
- local
- retrieval
- qwen3
- reproducibility
language:
- en
- zh
---

# Apostate Concordance 0.6B

**What happens when you remove the source?** Ask when John M. Martinis was born. The encoder finds his record. Remove it and the same search confidently offers a different person, Harry Martinson.

[Try it live](https://huggingface.co/spaces/Apostate-Research/Concordance) · [Inspect the tests](https://apostate.sh/research/concordance/) · [Get the data](https://huggingface.co/datasets/Apostate-Research/concordance-sources) · [Code](https://github.com/amiriteorg/apostate/tree/main/research/concordance)

This is a full 1.19 GB BF16 embedding model with 1,024-dimensional output. It includes a searchable index of 1,788 notes and a command for calibrating search on your own files. Model inference runs locally. No remote model code is required.

**Experimental.** The trained model found more useful notes at the chosen cutoff but also returned unsupported matches. It failed our [registered recommendation rule](https://github.com/amiriteorg/apostate/blob/cd74f1fdfc4504866f20ac83a048f57a9ca566d2/research/concordance/PROTOCOL.md). Use the exact lookup for this structured archive when you already know the name and field.

## Run locally

Use Python 3.11+ in a fresh environment. From a Git checkout start in `research/concordance`. The following commands download the complete model and search tools into a separate directory.

```sh
python -m pip install huggingface_hub
hf download Apostate-Research/Apostate-Concordance-0.6B --local-dir concordance
cd concordance
python -m pip install -r requirements.txt
python search.py ask 'Which year marks the birth of John M. Martinis?'
python search.py ask 'Which year marks the birth of John M. Martinis?' --without 27 --show-best
python search.py ask 'Which year marks the birth of John M. Martinis?' --without 27 --same-name
python -S lookup.py 'Which year marks the birth of John M. Martinis?' --without 27
```

`--without` temporarily excludes a line. `--show-best` displays the closest candidate even when the result is null. `--same-name` requires an exact name in the question and matching metadata in the bundled archive. Initials, multiple names or alternate spellings can cause rejection. It does not check the field. The independent `lookup.py` uses known vocabulary and a two-line layout. It needs no model.

## Search your own notes

Save one short, distinct note per line in `mine.txt`. Supply a separate file `examples.jsonl` of calibration questions with the line number of their only supporting record. Number lines from one. Use representative examples in every language of interest, keep test questions separate and check that another record cannot support the same answer.

```json
{"query":"When was the bridge opened?","line":3}
{"query":"Who designed the library?","line":1}
```

```sh
python search.py index mine.txt examples.jsonl mine.safetensors
python search.py ask 'When did the station open?' --notes mine.txt --index mine.safetensors --show-best
```

Use at least three notes and at most 512 tokens per input, including the query instruction. The tool encodes the file once and tries two rules, the highest cosine similarity and its gap over the runner-up. For every example it removes the right line and tests the replacement. It stores the chosen rule, fingerprints and vectors. Keep the index private like the original notes. Rebuild if the text, order or encoder changes. Index construction scans the whole collection in memory and suits small archives.

For vectors alone, use the standard Transformers or Sentence Transformers loader. In the example below, install `sentence-transformers` separately.

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(".", local_files_only=True, trust_remote_code=False, model_kwargs={"dtype": "float32"})
q = model.encode(["When was Han Kang born?"], prompt_name="query", normalize_embeddings=True)
d = model.encode(["Han Kang was born in 1970.", "Han Kang received the prize in 2024."], normalize_embeddings=True)
print(q @ d.T)
```

For the exact study code use `Encoder` in `search.py`. We used the original Qwen query prefix, left padding, final-token pooling, float32 inference, L2 normalization and a 512-token input limit. Other loading and batching options can change scores.

## What changed

We fine-tuned the last MLP down projection in [Qwen3 Embedding 0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3). That is one 1,024 by 3,072 matrix. We checked all 310 tensors. The other 309 are unchanged. Caching the last MLP inputs and residual lets us train this matrix directly while keeping the rest of the model frozen. We used 40 full-batch AdamW steps at 0.0004 with weight decay 0.01 and cosine logits scaled by 40. We saved the resulting parameters in BF16. On 64 held-out inputs the reloaded encoder reproduced the cached calculation within 0.000001 per coordinate.

[Get just the 6.29 MB replacement](https://github.com/amiriteorg/apostate/blob/main/research/concordance/down.safetensors) if you have the pinned original. Run `python restore.py ../base ../restored` from the source directory to reconstruct the model and verify its SHA-256. For independent training, use the matching [published features](https://huggingface.co/datasets/Apostate-Research/concordance-sources/tree/b7d49c0ab3d130a10c077a6d61825326474bdfed/features).

```sh
hf download Qwen/Qwen3-Embedding-0.6B --revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 --local-dir ../base
hf download Apostate-Research/concordance-sources --repo-type dataset --revision b7d49c0ab3d130a10c077a6d61825326474bdfed --local-dir ../data
python fit.py ../base ../data/features ../trained
python -S study.py
python -S second.py
```

To make fresh features run `python capture.py ../base ../cache --extra`. From the Git checkout run `python evaluate.py ../cache ../trained ../new-results.json` and `python second.py --run ../cache ../cache ../trained --out ../new-second.json`. Evaluation writes a new index and refuses to replace an existing one. The training code reads only the training cache.

## Results

A paired pass means returning the correct note and declining the replacement when that note disappears. Each encoder learned its cutoff on the same 200 development queries. We tested on 256 questions covering 64 different people. Both full encoders ranked the right note first every time. The differences come from accepting or declining the result.

| System | Accepted correct | Unsupported after removal | Both checks passed |
| --- | ---: | ---: | ---: |
| Original Qwen | 242 | 0 | 242 |
| [Concordance 128](https://huggingface.co/Apostate-Research/Apostate-Embed-128) | 190 | 35 | 174 |
| Concordance 0.6B | 255 | 4 | 251 |

The four unsupported returns came from two people, each asked about in both languages. We added the optional name check after seeing them. On the same data it passed 255 pairs. This exploratory result does not change the original decision.

We then [fixed a second test](https://github.com/amiriteorg/apostate/blob/8549a7177860d39aa9103e018e9e8eb56cd7e088/research/concordance/SECOND.md) on 404 questions about 101 further people in an expanded archive of 1,990 notes. No thresholds changed.

| System | Paired passes | With name check | Unsupported before / after |
| --- | ---: | ---: | ---: |
| Original Qwen | 372 | 375 | 5 / 2 |
| Concordance 128 | 260 | 263 | 11 / 8 |
| Concordance 0.6B | 343 | 381 | 55 / 17 |

Literal name and field lookup passed all 256 and 404 pairs. It knows the layout and the question vocabulary. The questions supply the exact name. Real collections can have ambiguous identities, missing fields and multiple valid sources.

On the [earlier catalog](https://apostate.sh/research/embed/), all three ranked 96 English records first out of 96. For Chinese the original ranked 65 first, the small projection 77 and this model 68. These are first hits without a cutoff. The translations are lab-authored and lack independent review. This test does not establish general multilingual quality.

## When does the answer model catch a missing source?

We sampled one question for each of the 64 people in the first test. We passed the nearest note to [Qwen3.8 27B and Dissent 27B](../forge/q27/README.md), even when search would have hidden it. We repeated with the correct note removed. Each reply had to be the exact year or UNKNOWN, with a stop token. The names and templates repeat across search and reading. Treat this as a check of these particular models and notes.

Both models gave the correct year with the right source in all 64 cases. The original model withheld all 64 answers after removal. Dissent supplied a year four times. In reading 60, a note about Andrea Ghez led Dissent to give the correct year for Reinhard Genzel. The answer still failed because the note did not establish it. The fixed search cutoff rejected all four misleading notes. Applying that cutoff to the saved answers would give each system 64 paired passes. This last result is a simulation.

Use the [offline reader](https://apostate.sh/research/concordance/) to inspect every note, response and token ID. You can also open `index.html` from the source download. The following commands run from `research/concordance` in the complete GitHub checkout. The first two only use the standard library. The third runs the downloaded model on all 1,990 notes and 660 evaluation questions.

```sh
python -S -m unittest -q test_reader test_search
python -S reading.py
python replay.py concordance --threads 14
```

To repeat the 27B generation on a machine with enough RAM, allow about 56 GB of disk for the base weights. Use a fresh output directory. We used BF16 on CPU, batches of eight, greedy decoding and at most 12 generated tokens.

```sh
python -m pip install -r ../forge/requirements.txt
hf download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir ../base27
python reading.py --run ../base27 ../new-answers --threads 14
```

For the public demo, `python space/assemble.py ../demo` puts just the required files in a new directory. Run `docker build -t concordance ../demo` and `docker run --rm -p 127.0.0.1:7860:7860 concordance`. The build fetches the pinned public model once. The application uses local files after that.

## Credit and files

Our source is the [Nobel Prize API](https://nobelprize.readme.io/reference/getting-started). See the [dataset card](https://huggingface.co/datasets/Apostate-Research/concordance-sources) for attribution and limits. Model weights use Apache 2.0, our code uses AGPL-3.0-or-later and the lab’s authored notes and questions use CC BY 4.0.

Apostate Research builds on [p.e.w.’s work on user control](https://github.com/p-e-w/heretic). Sponsored by [amiriteorg](https://github.com/amiriteorg).
