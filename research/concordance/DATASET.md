---
license: cc-by-4.0
language:
- en
- zh
task_categories:
- feature-extraction
- sentence-similarity
- question-answering
tags:
- retrieval
- hard-negatives
- source-attribution
pretty_name: Apostate Concordance · Source removal
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
  - split: validation
    path: data/dev.jsonl
  - split: test
    path: data/test.jsonl
  - split: extra
    path: data/extra.jsonl
---

# Apostate Concordance · Source removal

A person appears in two English notes. One gives a birth year and the other an award year. Can search find the right fact, then withhold an answer if that fact disappears?

[Run a search](https://huggingface.co/spaces/Apostate-Research/Concordance) · [Get the encoder](https://huggingface.co/Apostate-Research/Apostate-Concordance-0.6B) · [Rebuild the data](https://github.com/amiriteorg/apostate/tree/main/research/concordance)

| Split | People | Queries | Intended use |
| --- | ---: | ---: | --- |
| Train | 780 | 3,120 | Fit the last projection |
| Validation | 50 | 200 | Choose a cutoff |
| Test | 64 | 256 | Measure the frozen search rules |
| Extra | 101 | 404 | Test a separate name check on new people |

We use one English and one Chinese question per fact. Names preserve the spelling in the source. The lab wrote the translations without independent review. There are 995 distinct people across all four splits. The primary split uses award years through 2014, 2015–19 and 2020–26 respectively.

## Reproduce the removal

Index every line of `data/notes.txt` for validation and test. Use `data/expanded.txt` for the extra set. Line numbers start at one. First retrieve against the entire index. Then remove only `line` and repeat. Keep `other_line`. A pass requires the correct accepted note followed by no result. `other_fact` is a plausible competing note. A different person can also rank first. For training, use only the 1,560 lines referenced in the training split.

For each query we include the relevant fact and year, competing line, target field and a link to the public source. Names and repeated patterns make literal lookup unusually strong. Questions sharing a name are related. This is a controlled test of source removal. It cannot establish performance on unrestricted search.

The `features/` directory holds the last-token MLP inputs, residuals and original embeddings from a [pinned encoder](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3). In each file, distinct documents in ascending line order precede queries in JSONL order. The extra cohort uses `secondary.safetensors`. These caches let you reproduce the fit without rerunning the transformer.

[First protocol](https://github.com/amiriteorg/apostate/blob/cd74f1fdfc4504866f20ac83a048f57a9ca566d2/research/concordance/PROTOCOL.md) · [Second protocol](https://github.com/amiriteorg/apostate/blob/8549a7177860d39aa9103e018e9e8eb56cd7e088/research/concordance/SECOND.md)

## Correction

The initial export marked 390 Chinese training prompts ending in a full stop as English. Version 0.71.1 fixes those language labels. Each split now has equal numbers of English and Chinese questions. The text, source links, training inputs, evaluation splits and model weights are unchanged.

## Sources

Apostate Research extracted names, years, prize fields and record IDs from the [Nobel Prize API](https://nobelprize.readme.io/reference/getting-started) on 31 December 2026. We selected individual recipients of a single prize with a known birth year. The separate Economic Sciences award is reserved for the extra cohort. [Data terms](https://www.nobelprize.org/about/terms-of-use-for-api-nobelprize-org-and-data-nobelprize-org/). The lab is independent and has no affiliation with the source. Our authored text is CC BY 4.0. Please credit Apostate Research and link back to this collection.
