---
license: agpl-3.0
base_model: google/embeddinggemma-2
datasets:
- Apostate-Research/paper-retrieval-2026-12
pipeline_tag: feature-extraction
library_name: pytorch
tags:
- retrieval
- embeddings
- safetensors
- local
---

# Apostate Concordance · Paper-128

Search papers or your own short notes on a CPU. This experimental model maps a 768-dimensional text embedding to 128 numbers. It comes with a searchable index of 992 recent papers, the training recipe and the rank of every test paper.

**Use it when vector storage matters.** Each float32 vector takes 512 bytes, one sixth of the original. Encoding new text still requires [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2/tree/f9972ac22e696a105c482202646979e33e4b5a1e). The 399,592-byte file holds the projection and two means. Keep the full vectors if first-place accuracy is your priority.

[Apostate Research](https://apostate.sh/research/paper/) · [Model](https://huggingface.co/Apostate-Research/paper-128) · [Data and cached features](https://huggingface.co/datasets/Apostate-Research/paper-retrieval-2026-12) · [Source](https://github.com/amiriteorg/apostate/tree/main/research/paper)

## Try it locally

Use a fresh Python 3.12 environment. The commands below download public files. Inspect the scripts before running them. The encoder reads the pinned checkpoint locally and uses the installed Transformers implementations. No serving endpoint, GPU or remote model code is required.

```sh
python -m pip install "huggingface_hub==2.8.0"
hf download Apostate-Research/paper-128 --local-dir paper-128
cd paper-128
python -m pip install -r requirements.txt
hf download google/embeddinggemma-2 --revision f9972ac22e696a105c482202646979e33e4b5a1e --local-dir ../base
python paper.py search ../base "retrieval for long documents" --limit 5
```

Already have the project? Start inside `research/paper` with the requirements and base downloads. To search personal notes, put one passage per line in a UTF-8 file. The tool rejects blank lines and inputs over 512 tokens including the prefix. It refuses to open an index with different source text, model or role.

```sh
python paper.py embed ../base notes.txt notes.safetensors
python paper.py search ../base "my question" --texts notes.txt --index notes.safetensors
python paper.py embed ../base questions.txt queries.safetensors --query
```

The output tensor is named `vectors`. Each row is a unit vector in input order. Use dot products between query and document rows. Keep vectors private along with their source text. The command displays matching lines.

## What we measured

For each test query, rank 992 titles using three keyword phrases from its source paper. There are 128 test queries from December 23–30, 2026. A hit means finding that particular paper. Other relevant papers receive no credit.

| Method | First | First 5 | First 10 | Mean reciprocal rank |
|---|---:|---:|---:|---:|
| EmbeddingGemma 2, all 768 | 62 | 88 | 94 | .575 |
| First 128, normalized | 54 | 75 | 81 | .496 |
| Centered first 128 | 59 | 77 | 88 | .529 |
| **Paper-128** | **58** | **78** | **90** | **.531** |
| OpenSearch sparse | 54 | 83 | 87 | .519 |
| Paper-128 + sparse | 60 | 84 | 96 | .559 |

The projection gained six first-place hits and lost two against the plain 128-dimensional prefix. Centering alone got one more first-place hit than Paper-128. The full model placed four more papers first. The differences are small. This is a pilot on one subject area with machine-generated queries. We have no evidence of a general improvement on human searches, other domains or languages.

## Training and evaluation

We used one public response per date from [Hugging Face Daily Papers](https://huggingface.co/papers). We froze 992 unique titles and 572 queries. The other 420 titles remain as distractors. Dates refer to the daily listing. We used no abstracts or full papers.

1. Use the base model’s search and document prefixes, mean pool all non-padding positions, then normalize. Compute separate query and paired-title means on training pairs only. Subtract the appropriate mean before projection and normalize again after it.
2. Initialize a shared 128 × 768 matrix to select the first 128 coordinates. Fit it with symmetric contrastive cross-entropy, temperature 0.045 and full-batch AdamW at 0.002 with weight decay 0.01. Every other paired example in the batch serves as a negative.
3. Fit on 372 pairs from December 1–17. Select one of 1, 4, 12 and 32 steps by reciprocal rank on 72 December 18–22 queries among titles available through the 22nd. One step won. Refit from scratch on all 444 earlier pairs. The held-out 128 queries and their titles never enter the fit or step selection.
4. Sort decreasing dot products with ties in snapshot order. Mean reciprocal rank averages one divided by the source rank. The hybrid result adds reciprocal ranks with a constant of 60 for Paper-128 and the [pinned OpenSearch sparse encoder](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-asym-multilingual-v1/tree/78d58ddbbe5978106f3aa4708471e1bc2fe1d851). The sparse comparison uses a local implementation of its pooling and projection with native ModernBERT and GTE backbones. The default CLI uses Paper-128 alone.

## Reproduce without either base model

From the downloaded model folder, load the frozen features and train on CPU. The verification script recomputes all rankings from cached features, including the closest paper for every method. Use fresh output directories. Floating point results can vary across platforms.

```sh
hf download Apostate-Research/paper-retrieval-2026-12 --repo-type dataset --local-dir ../cache
python -m unittest test_paper
python verify.py . ../cache
python fit.py ../cache ../refit
python score.py ../cache ../refit
```

To encode the metadata from scratch, use the same local base folder as above. The sparse checkpoint is needed only for the comparison. The script reads weights, tokenizer data and configuration from disk. Cache generation uses a CPU in float32, six threads and batches of 16.

```sh
hf download opensearch-project/opensearch-neural-sparse-encoding-asym-multilingual-v1 --revision 78d58ddbbe5978106f3aa4708471e1bc2fe1d851 --exclude "*.py" --local-dir ../sparse
mkdir ../fresh
cp papers.jsonl ../fresh/
python encode_data.py dense ../base papers.jsonl ../fresh/dense.safetensors
python encode_data.py sparse ../sparse papers.jsonl ../fresh/sparse.safetensors
python fit.py ../fresh ../new-fit
python score.py ../fresh ../new-fit
```

See `training.json`, `results.json`, `base-hashes` and `SHA256SUMS` for the step choice, paired ranks, pinned inputs and checksums. The projection is optional. Remove it by using the base model directly and rebuilding the vector index.

Apostate Research, sponsored by [amiriteorg](https://github.com/amiriteorg). The new projection and code follow the project’s AGPL-3.0-or-later license. The separate checkpoints retain their upstream licenses. Bibliographic metadata and keyword phrases are credited to the source records.
