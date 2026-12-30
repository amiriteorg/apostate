# Does choosing five papers first help find the evidence?

We checked labels, duplicate counts and input sizes before writing this protocol. Freeze it before running any retrieval scores. Use the existing CPU, the published [passage search](https://github.com/amiriteorg/apostate/tree/v0.66.0/research/passages) and frozen [Granite small English r2](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2/tree/2ab6fa8ea2d674564defd37171ae19079b864b33). Make no changes to the weights or settings based on these results.

## Fresh questions

Use only the development file from [QASPER v0.3](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz). Its SHA-256 is `2ae7ee62a65b1c4225791c70de80c2aad4e8998cf1fd4f09a53103db4f21af93`. We have not used this split to select methods. [Dasigi et al.](https://aclanthology.org/2021.naacl-main.365/) describe how writers saw titles and abstracts. Some questions could fit several papers. Pretraining overlap is unknown.

Keep 281 papers in ascending ID order, preserving question, section and paragraph order within each. Collapse whitespace. Search the 13,266 nonempty body paragraphs. The targets are the union of body paragraphs matching a citation exactly after whitespace normalization, from annotations with an answer. One hit can give only partial support.

Start with all 1,005 questions. Compare case-folded alphanumeric question strings with those in the previous [test split](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz). Set aside 108 prior matches and 11 subsequent copies within the new split. Of 886 remaining, 782 have matching evidence across 269 source papers. Use these 782 as the primary set. Also show the full 888 with evidence before excluding repeats. Keep the missing labels and exclusions visible. Never drop a scored question because the shortlist missed its paper.

## Methods

1. Use BM25 on each title followed by the abstract. Select the first **five** papers. Break ties in paper order. If no paper scores above zero, search all papers. Also show one and twenty papers as diagnostics. No selection among these widths.
2. Keep the body paragraphs of the selected papers in the original corpus order. Use the same global BM25 document frequencies and average paragraph length in every run. Compare normalized Granite vectors by cosine only for the candidate paragraphs. Rank both lists within the candidates, then sum reciprocal ranks 1 / (60 + rank), with one-based ranks and no word contribution for zero lexical score. Break ties in corpus order.
3. Compare with the same combination over all paragraphs. Also compare BM25 alone with and without the five-paper step. Use the [prior tokenization, BM25 settings and pooling](https://github.com/amiriteorg/apostate/blob/v0.66.0/research/passages/PROTOCOL.md). Record the number of candidate vectors compared, separately from indexing and model loading.

## Decision

The primary outcome is finding any cited paragraph in the first five results. Count first, top five, top ten and mean reciprocal rank. If the source was excluded, count a miss and zero reciprocal rank. Show paired gains and losses against the all-paper baseline and separate excluded sources from misses after selection.

Report the change in top-five hit rate and a 95% paired percentile bootstrap interval. Group questions by source paper, then sample the same number of papers with replacement in each of 10,000 draws. Include all their eligible questions with multiplicity. Use sorted paper IDs, Python Random(67).randrange for each draw and sorted draw indices 249 and 9749, zero-based. Only recommend the five-paper step for the combined search if the lower endpoint exceeds zero and first-place hits do not decrease. Publish losses and the decision either way.
