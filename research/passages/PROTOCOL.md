# Does the abstract help? Can we find the supporting paragraph?

We inspected the input schema, sizes and label coverage, then fixed these tests before running retrieval. Use existing hardware and frozen weights. No fitting, generation or tuning on the test. Publish the outcome and the misses either way.

## Questions

Use the [QASPER test split v0.3](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz) from [Dasigi et al.](https://aclanthology.org/2021.naacl-main.365/). The uncompressed JSON SHA-256 is `6e29ad410e6e39aa1936017fb965b30a20eb2e7751997f55b97c9d281aa884e5`. It is independent of our earlier development and LitSearch evaluations. Base model training overlap is unknown.

Keep all 1,451 questions and 416 papers, including repeated questions. Use ascending paper ID, then original question, section and paragraph order. Collapse whitespace and skip empty paragraphs. The paper containing the question is its source. Writers saw titles and abstracts. A question may fit other papers too. This is a new retrieval experiment, separate from the official question answering evaluation.

## Find the source

Rank the papers by title alone and by title plus a newline and abstract. Test BM25, [Paper-256](https://huggingface.co/Apostate-Research/paper-256/tree/0e8aae5acc132a5a9838f702f9d5ebf51660d912), its full [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2/tree/f9972ac22e696a105c482202646979e33e4b5a1e) encoder, [Octen-Embedding-0.6B](https://huggingface.co/Octen/Octen-Embedding-0.6B/tree/b54faa2ba2ae9eb618f88526cec6dae3287eb5f8) and [Granite small English r2](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2/tree/2ab6fa8ea2d674564defd37171ae19079b864b33). Also score BM25 on each complete paper, appending all body paragraphs. Use no section names, captions from the figures array or answer text.

Use cosine similarity. Keep the published Paper-256 prefixes, means, projection and signed bytes. Use the same frozen inputs for its full encoder. For Octen use the checkpoint's query and document prompts and last token. Use the first token for Granite with no added prompt. Use CPU float32 and no text truncation.

Report first, top five, top ten and mean reciprocal rank. Count paired first-place gains and losses. Call the abstract useful for Paper-256 if it finds more sources first and at least as many in the top ten as titles alone.

## Find evidence

A hit is any body paragraph exactly matching one cited by an annotator who supplied an answer, after collapsing whitespace. Take the union across annotations on the source paper. There are 19,817 candidate paragraphs and 1,309 questions with at least one match. Keep the other 142 visible as unscored for evidence and include them in paper search. One paragraph may support only part of an answer.

Search all body paragraphs directly with BM25, Granite and reciprocal rank fusion. Sum 1 / (60 + rank) over the two lists, using one-based ranks. Give a paragraph with zero lexical score no BM25 contribution. Also filter each global ranking to the known source paper, retaining global term statistics and ranks for fusion. Report the two settings separately.

Use the same metrics as paper search. The primary evidence measure is a hit in the first five paragraphs across all papers. Recommend fusion for this use only if it beats both methods in the top five and matches or beats both in first place. Count paired gains and losses in the top five against each component.

Use BM25 with k1 = 1.2 and b = 0.75. Split case-folded Unicode letters and digits at other characters. Score each distinct query word once with IDF log(1 + (N − df + 0.5) / (df + 0.5)). Break ties by the fixed input order in every ranking. Publish ranks and IDs, leaving the papers and annotations at their source.
