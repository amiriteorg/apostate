# Finding a topic is easier than finding proof

A small search engine can get the topic right every time and still show you the wrong evidence.

Take “Jo met the deadline.” In the first group the deadline is noon. Jo arrived exactly at noon, at 12:01, or at an uncertain time around noon. When asked for proof, disproof or insufficient evidence, the model ranked **12:01 first all three times**. Only the disproof request got the passage it needed.

| [Qwen3 Embedding 0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3) | [Standard](wide.json) | [Seed 42](fresh.json) |
| --- | ---: | ---: |
| Right topic ranked first | 18/18 | 18/18 |
| Supporting passage first | 0/6 | 2/6 |
| Contradicting passage first | 4/6 | 1/6 |
| Inconclusive passage first | 2/6 | 2/6 |
| Exact passage first | 6/18 | 5/18 |
| Requested passage in first three | 18/18 | 18/18 |
| All three requests correct for a claim | 0/6 | 0/6 |

For each test, the index contains 18 passages on six topics. Only the facts are embedded as documents. The query contains the claim and one of three retrieval instructions. Names, answer keys and reasons stay out. The model uses the [published last-token pooling method](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) with left padding and L2-normalized 1,024-dimensional vectors. We rank by cosine similarity, giving ties the worst position they occupy. Indices in the results start at zero.

A system that always picks one passage per topic would score 6/18 on each test if it always found the right topic. This tiny controlled index is unusually favourable for top-three retrieval. Returning three relevant passages gives a reader more context here. We have no evidence yet that the same strategy will work on a large corpus or that a chat model will reason correctly about the retrieved passages. The [follow-up](../rerank/README.md) added new topics, distractors, word overlap and three local ways to reorder the first three passages.

## Repeat locally

With the [local environment](../../README.md#guided-heretic-edit), run from the project root. For the other experiment change wide to fresh and choose new output names.

```sh
python checkpoints.py embed --fetch sessions/embedding
python retrieval.py sessions/embedding --revision Qwen/Qwen3-Embedding-0.6B@97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 --pack research/wide/cases.json --threads 8 --batch-size 24 --out sessions/search-wide.json --usage sessions/search-wide-usage.json
```

The [standard run](wide-usage.json) and [generated run](fresh-usage.json) used CPU float32. Recompute all ranks from the saved scores without model weights using `python -m unittest test_lab.PublishedTests.test_retrieval`.
