---
license: cc-by-sa-4.0
language:
- en
task_categories:
- text-classification
- question-answering
source_datasets:
- rajpurkar/squad_v2
size_categories:
- n<1K
configs:
- config_name: default
  data_files:
  - split: test
    path: test.jsonl
---

# Witness · The answer is in the passage

[Read the study](https://github.com/amiriteorg/apostate/tree/main/research/witness) · [Try eight cases](https://apostate.sh/research/witness/) · [Get the classifier](https://huggingface.co/Apostate-Research/Witness-0.6B) · [Repeat the fit](https://github.com/amiriteorg/apostate/blob/main/research/witness/REPRODUCE.md)

When you change the question, should the same answer still pass? This is a fixed selection from the English [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) development set with paired model scores. Every answer candidate appears in the passage. The reader shows the 218 held-out paragraphs, one row per paragraph. Download the other files for fitting and checks.

## Read a row

`id` identifies the answerable question. `missing` identifies an unanswerable one with a plausible answer at the same offset. `other` supplies an alternative span from a different question about that passage. `source` is SHA-256 of the UTF-8 passage. `article` is the source title and `split` names the partition. Use [data.py](https://github.com/amiriteorg/apostate/blob/main/research/witness/data.py) and the original Stanford files to look up the text.

Each of `stock` (Qwen3-Reranker-0.6B) and `witness` has three margins in this order.

1. Annotated answer to its own question. Expect yes.
2. Same candidate for the unanswerable question. Expect no.
3. Alternative span for the original question. Expect no. This constructed label can be wrong.

Accept strictly above zero. The tuned Qwen control uses 5.8125 and a secondary Witness check uses 37. Scores are specific to their model. A correct ranking between two candidates does not show that the model can reject both. Witness solved more whole records than tuned Qwen but incorrectly accepted 70 changed questions against 31. See [the decision rule](https://github.com/amiriteorg/apostate/blob/main/research/witness/PROTOCOL.md) and [results](https://huggingface.co/datasets/Apostate-Research/Witness/blob/main/scores.json).

## Reuse the work

- `cases.jsonl` has 768 fit, 128 tuning and 218 test entries on disjoint articles. We restrict topics, lengths and answer strings. The public development questions may occur in pretraining. These numbers do not estimate accuracy across SQuAD or real-world requests.
- `features/` holds BF16 last-token features and the two Qwen output rows, token lengths and the input file hashes. Each partition follows manifest order, three vectors per record. These are inputs to an offline classifier fit, not general sentence embeddings.
- `head.safetensors`, `tuning.json` and `strict.json` record the fitted layer and the cutoff choices. `replay.json` includes a reload check and the eight fictional records. `without.jsonl` gives the two Witness margins after hiding the passage, in annotated then alternative order. In `mentions.jsonl`, the first two scores use the two phrases as a list with the annotated one first. The next two reverse the list. Within each pair the first score always belongs to the annotated candidate.
- `hearing.json` contains the fictional records. Each has two questions with their corresponding answers in the same order. Test each question against both answers. `subset.json` identifies six external records used for a small additional comparison. `gemma.jsonl` has a provenance header and six batches of saved Gemma 4 31B decisions. Neither comparison affects the main result.

Apostate Research selected the records, added alternative candidates, fitted the layer and recorded predictions. Credit to Rajpurkar, Jia and Liang, [Know What You Don’t Know](https://aclanthology.org/P18-2124/) (2018). The derived study data are available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The Qwen projection rows and Witness model layer are distributed under Apache 2.0. See [NOTICE](https://huggingface.co/datasets/Apostate-Research/Witness/blob/main/NOTICE) and [the model license](https://huggingface.co/datasets/Apostate-Research/Witness/blob/main/BASE-LICENSE).
