---
license: apache-2.0
library_name: transformers
pipeline_tag: text-classification
language:
- en
base_model: Qwen/Qwen3-Reranker-0.6B
datasets:
- Apostate-Research/Witness
- rajpurkar/squad_v2
tags:
- qwen3
- evidence
- local
- experimental
---

# Witness 0.6B

[Try a passage](https://huggingface.co/spaces/Apostate-Research/Witness) · [Study and code](https://github.com/amiriteorg/apostate/tree/main/research/witness) · [Rebuild the classifier](https://huggingface.co/datasets/Apostate-Research/Witness)

**Experimental.** Give Witness a short passage, a question and a proposed answer. It predicts whether the passage supports that answer to that question. It often mistakes a mention for evidence. It missed our [criterion for recommending it](https://github.com/amiriteorg/apostate/blob/10c8a80452f1c90b1f9cc6077d06ea4db01db021/research/witness/PROTOCOL.md).

## Try it locally

Use a fresh Python 3.12 environment. Read the [helper](https://huggingface.co/Apostate-Research/Witness-0.6B/blob/main/witness.py) before running it. After the download, inference runs locally with Transformers and remote code disabled.

```sh
python -m pip install huggingface_hub
hf download Apostate-Research/Witness-0.6B --local-dir witness
python -m pip install -r witness/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.16.0+cpu'
printf '%s\n' 'Mara proposed an appeal. Ivo signed it.' > passage.txt
python witness/witness.py witness passage.txt 'Who signed the appeal?' Ivo
```

Use the supplied three-field prompt. The model was tested on English input up to 512 tokens including the template. The score is the supported logit minus the unsupported logit. A positive margin predicts support. Its size does not give a probability. A score of zero rejects. A raw sentence in a generic classification widget omits the question and proposed answer.

## What worked and what failed

We kept the [Qwen3 reranker](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/tree/e61197ed45024b0ed8a2d74b80b4d909f1255473) frozen. We fitted one vector to its last token, using opposite rows for the two classes. This is a native `Qwen3ForSequenceClassification` checkpoint. The 1,024 learned coefficients come from 768 selected [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) paragraphs. We chose the settings on 128 more and tested on 218 paragraphs from 28 other articles. Every candidate appears in the passage.

| On 218 held-out paragraphs | Qwen with tuned cutoff | Witness |
| --- | ---: | ---: |
| All three decisions correct | 28 | 81 |
| Accepted supported answer | 76 | 157 |
| Accepted it for an unanswerable question | 31 | 70 |
| Accepted a different answer to the original question | 48 | 28 |

The 39 extra false approvals on changed questions rule out recommending this model as an evidence filter. A stricter cutoff of 37 still made 39 such errors. In a separate forced choice Witness ranked the annotated answer ahead of the other span 211 times. This comparison assumes one answer is right. When we replaced the passage with a placeholder, that count fell to 65. On eight fictional records, Witness never got all four decisions right for a record. The high ranking score did not carry over to that test. See the [withheld-passage control and full limitations](https://github.com/amiriteorg/apostate/tree/main/research/witness#does-it-need-the-passage).

Use it to study errors and inspect candidate rankings. Check the original source yourself. The model cannot establish whether a source is true. It can miss negation or paraphrase. The extra negative spans are constructed, so some may be valid alternatives. The public source articles could occur in pretraining. This study measures neither general truthfulness nor willingness to discuss a topic.

Model and tokenizer under Apache 2.0. Apostate Research's helper is AGPL-3.0-or-later. See [NOTICE](https://huggingface.co/Apostate-Research/Witness-0.6B/blob/main/NOTICE) for modifications and credit to Qwen and to Rajpurkar, Jia and Liang for SQuAD 2.0 (CC BY-SA 4.0).
