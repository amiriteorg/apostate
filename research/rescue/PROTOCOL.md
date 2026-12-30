# Can one word match recover evidence outside a shortlist?

The [previous study](https://github.com/amiriteorg/apostate/tree/v0.67.0/research/shortlist) lost 29 top-five hits against unrestricted combined search. For 27 of them, selecting five papers dropped the original source. Freeze this test after inspecting input sizes, overlap and labels, before applying the new rule or ranking any new questions.

## One change

Keep the same five papers. Take the single highest BM25 paragraph across **all** papers. If its score is positive and its paper was left out, put it in the fifth slot, replacing the fifth result. Otherwise keep the list unchanged. Never move the first four results. Do not look further down the word ranking or use labels to choose a result.

Compare against the unchanged top five from the same five papers. Use the [prior settings](https://github.com/amiriteorg/apostate/blob/67b514f54043f7a253792b19aa8078257d737b0e/research/shortlist/PROTOCOL.md). BM25 ranks papers by title and abstract. Search all papers if every description scores zero. For paragraphs, use global BM25 statistics and cosine similarity with [frozen Granite small English r2](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2/tree/2ab6fa8ea2d674564defd37171ae19079b864b33). Combine one-based ranks within the selected paragraphs by summing 1 / (60 + rank), with no lexical contribution to zero matches. Break ties in original corpus order. Never truncate or fit the encoder.

Also report three diagnostics. Compare with full combined search to count lost hits due to source exclusion, repeat the five-slot comparison using words alone, and compare six combined results with the same outside match in slot six against six unchanged. These cannot change the primary decision. Count paragraph vector comparisons separately from the additional lexical work. Make no latency claim from counts.

## Independent papers

Use [QASPER v0.3](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz), file `qasper-train-v0.3.json`, SHA-256 `9458bfe76074a8fa8d1685af02bcc73537aa6d338ad20591dfaff1946bc88bf4`. We reserve this split for evaluation. It has 888 papers and 46,882 nonempty paragraphs. It is called “train” upstream. Model pretraining overlap is unknown. [Question writers saw the titles and abstracts](https://aclanthology.org/2021.naacl-main.365/). Some questions fit several papers and a citation may support only part of an answer.

Use the [same parser](https://github.com/amiriteorg/apostate/blob/v0.67.0/research/passages/corpus.py) and exclusion order. Sort by paper ID. Keep source order within each paper. Match the body text after collapsing whitespace to any citation by an annotator who supplied an answer. From 2,593 questions, set aside 244 whose wording occurs in either prior split and 22 subsequent repeats within this split, retaining only alphanumeric characters after case folding. Of the 2,327 remaining, 1,886 have matching evidence across 793 papers. Score all 1,886, including questions where the paper was dropped. Also report all 2,098 questions with matching evidence before exclusions.

Separately replay the 782 eligible development questions from the prior study. Identify recoveries among the original 27 source losses and any new losses across all 782. Keep the replay out of the independent comparison.

## Decision

A hit is any cited paragraph in the first five results. Count paired gains and losses from changing slot five. Report the change in hit rate with a 95% paired percentile interval from 10,000 resamples of the 793 source papers with replacement. Group by sorted source IDs, sample with Python Random(68).randrange, include all eligible questions of each sampled paper with multiplicity and use sorted zero-based draw indices 249 and 9749.

Recommend replacing slot five for combined search only if the lower endpoint exceeds zero, the first four results are unchanged, and the rule needs no extra paragraph vector comparisons. Publish the outcome and the individual gains and losses regardless.
