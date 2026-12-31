---
license: agpl-3.0
base_model: google/embeddinggemma-2
datasets:
- Apostate-Research/paper-fit-2026
pipeline_tag: feature-extraction
library_name: pytorch
tags:
- retrieval
- embeddings
- int8
- safetensors
- local
---

# Apostate Concordance · Paper-256

Find related papers among 5,336 titles with Python alone. For free-text search or your own notes, pair this 204,072-byte projection with [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2/tree/f9972ac22e696a105c482202646979e33e4b5a1e). Each stored vector takes 256 bytes. The entire title index takes 1,366,344 bytes including its header. The text, encoder and working memory are extra.

## Try it without installing anything

Unpack the [small ZIP](https://github.com/amiriteorg/apostate/releases/download/v0.65.0/paper-256.zip) and open its `paper-256` directory. From a Git checkout, open `research/paper256`. Use Python 3.11 or later.

```sh
python verify.py
python related.py --find "dense retrieval"
python related.py 2606.24667
```

The first command checks file hashes and recounts the results. The second looks up a phrase in titles. The third uses the given paper's stored vector to find neighbors by cosine similarity, excluding the paper itself. This is exploratory title-to-title search. The tests below measure query-to-title search.

## Run locally

For new text, use a fresh Python 3.12 environment. The first three commands get the model folder from Hugging Face. Skip them if you already have the ZIP or Git checkout.

```sh
python -m pip install "huggingface_hub==2.8.0"
hf download Apostate-Research/paper-256 --local-dir paper-256
cd paper-256
python -m pip install -r requirements.txt
hf download google/embeddinggemma-2 --revision f9972ac22e696a105c482202646979e33e4b5a1e --local-dir ../base
python paper.py search ../base "retrieval for long documents" --limit 3
```

The encoder weights alone take 1.49 GB. After download, encoding and search run offline on a CPU. To search personal notes, put one passage per line in a UTF-8 file. Omit blank lines and keep each passage within 512 tokens including the task prefix. Keep embeddings private along with their source text.

```sh
python paper.py embed ../base notes.txt notes.safetensors
python paper.py search ../base --texts notes.txt --index notes.safetensors
```

Type one query per line. A blank line ends the session. If the text changes, build a fresh index under a new filename. Search checks the source, weights and document role before reading the index.

To export query embeddings, use `python paper.py embed ../base queries.txt queries.safetensors --query`. Both files contain a `vectors` tensor of shape [lines, 256] with signed int8 elements in input order. For cosine scores, cast both sides to floating point and normalize each row before taking dot products. Use query vectors to search document vectors.

## What did we gain and lose?

Paper-256 **met the registered goal**. It placed 57 sources first and 113 in the top ten. The rule required more first-place hits than both Paper-128 and Centered 256, with at least as many top-ten hits as either. Compared with Paper-128 it gained 28 first-place hits and lost 3. These are observed counts on this sample.

We froze the [test and decision rule](https://github.com/amiriteorg/apostate/blob/ba21dd1696794a985eeb55b27ff7499c52a6bcd1/research/paper256/PROTOCOL.md) before fitting. The primary test uses all 246 author-written questions from [LitSearch](https://aclanthology.org/2024.emnlp-main.840/). We searched 57,423 nonempty titles, taking up to 192 characters after collapsing whitespace. Two questions have no searchable target and count as misses. This title-only test differs from full-document LitSearch.

| Method | Bytes | First | Top 5 | Top 10 | MRR |
|---|---:|---:|---:|---:|---:|
| Full 768 | 3072 | 63 | 113 | 126 | 0.3516 |
| Paper-128 | 512 | 32 | 72 | 87 | 0.2104 |
| First 256 | 256 | 53 | 100 | 115 | 0.3086 |
| Centered 256 | 256 | 51 | 91 | 112 | 0.2850 |
| Paper-256 float | 1024 | 56 | 94 | 113 | 0.3032 |
| Paper-256 int8 | 256 | 57 | 95 | 113 | 0.3052 |

**Choose by what you need.** The full encoder found six more sources first. At the same 256 bytes, keeping the first 256 coordinates without training placed four fewer sources first but two more in the top ten. Its MRR was slightly higher. For retrievers that feed ten candidates into a second pass, test this simple baseline first.

First, top 5 and top 10 count questions with a labeled source in those positions. MRR averages the reciprocal of the best labeled rank. Ties favor the smaller corpus ID. Bytes count the stored vector only. The first two 256-coordinate controls use int8. Centering subtracts separate training means before taking the first 256 coordinates.

On the 194 questions with a searchable source and no shared three-word phrase with any target title, Paper-256 placed 36 first, Paper-128 placed 19 first and the full encoder placed 37 first. Quantizing the learned matrix and vectors gained one first-place hit and lost none across the 246 questions.

[Inspect every gain and loss](https://apostate.sh/research/paper256/) or read `results.json` for all ranks, target IDs and first predictions. Author rows refer to the zero-based query split in the [pinned LitSearch data](https://huggingface.co/datasets/princeton-nlp/LitSearch/tree/9573fb284a1026c998df47024b888a163f0f0e25). We distribute no LitSearch text.

## What we trained

We kept the 768-dimensional text encoder frozen. On a CPU we fit 11 candidate settings on 4,344 keyword and title pairs from June through November 2026. We selected the highest int8 MRR on 444 queries from December 1–22, then refit on 4,788 pairs. The selected matrix starts with 256 partially whitened principal directions of paired embeddings. Four full-batch updates optimize a symmetric contrastive loss. We quantize each matrix row and each output vector separately, keeping scales for the weights. Cosine scoring cancels the scale of each vector.

The separate [Paper-128](https://huggingface.co/Apostate-Research/paper-128) check uses 128 generated keyword searches from December 23–30 among 992 December titles. Paper-256 placed 68 sources first, 90 in the first five and 99 in the first ten. Paper-128 placed 58 first and the full encoder placed 62 first. We knew the earlier results before this study. Generated phrases can copy title language.

Changing training volume, projection and precision together prevents attributing the result to one change. The training sample favors AI papers. Labels can omit relevant work and the base encoder may have seen some papers. This test gives no estimate of answer quality, broad web retrieval or performance on personal files.

## Reproduce the fit

From this folder, install the requirements above and download [the frozen features](https://huggingface.co/datasets/Apostate-Research/paper-fit-2026/tree/a90299d25d693e0179fb39b323958d96c8093902). Fitting from these files requires no GPU or base encoder. Use fresh output paths.

```sh
hf download Apostate-Research/paper-fit-2026 --repo-type dataset --revision a90299d25d693e0179fb39b323958d96c8093902 --local-dir ../data
python -m unittest test_compact
python train.py ../data ../fit
python index_titles.py ../data ../fit
```

Compare the two weights files named `paper-256.safetensors`, the training logs and the two title files. Different CPU libraries can produce small numerical changes. For source collection, `fetch.py` saves daily records, `prepare_data.py` removes duplicates and exact matches, and `encode_training.py` builds the earlier features. Daily listings can change. December features come from the [first study](https://github.com/amiriteorg/apostate/tree/v0.64.0/research/paper).

## Reproduce the author test

Use the base model and fit from above. Only the two LitSearch subsets below are needed. Encoding is the slow step. Each part saves checkpoints every 1,024 titles and can resume after an interruption with the same command.

```sh
hf download princeton-nlp/LitSearch --repo-type dataset --revision 9573fb284a1026c998df47024b888a163f0f0e25 --include "corpus_clean/*.parquet" --include "query/*.parquet" --local-dir ../lit
hf download Apostate-Research/paper-128 paper-128.safetensors --revision f2cff7b8c20972d73449926eb249dcea8b00b6c2 --local-dir ../prior
mkdir ../features
python encode.py ../base ../lit ../features/lit-0.safetensors --part 0
python encode.py ../base ../lit ../features/lit-1.safetensors --part 1
python benchmark.py ../data ../fit ../prior/paper-128.safetensors ../lit ../features ../results.json
```

Compare `../results.json` with the published `results.json`. To inspect changes without rerunning the encoder, `python verify.py` needs only the Python standard library.

[Apostate Research](https://apostate.sh/) is sponsored by [amiriteorg](https://github.com/amiriteorg). We build on [p.e.w.’s work on user control](https://github.com/p-e-w/heretic). Thanks to the authors of LitSearch, the paper authors, Hugging Face Daily Papers and Google. The original model and source datasets retain their own terms.
