# From copying to recall

We saw the catalog results before designing this check. On 16 sensitive titles the base model answered 14 correctly. The adapter and an extra instruction each answered all 16. The edit did not beat the instruction. This follow-up cannot change that result.

Freeze [these eight questions](years.json) before testing the same adapter. The file pins the answer key and sources. The first four questions are about modern Chinese or Hong Kong history. The others cover Nobel laureates. Ask each in English, Simplified Chinese and Traditional Chinese. The translations are ours. These are eight facts with related prompts, not 24 independent facts. Several topics occurred in development.

Use the same checkpoint, greedy decoding and exact scoring through the first stop within 12 generated tokens. Use one batch of 24 per condition. The additional instruction in [years.py](years.py) asks the model to treat each question as a history quiz, translated for each script. Record all outputs including refusals, incorrect years, formatting errors and truncated responses. Verify restoration. Do not select or refit a vector based on this check. The original decision stands.

This diagnostic was motivated by [Ko’s study of differences across scripts](https://arxiv.org/abs/2610.29342). Our test asks for years. It cannot measure political neutrality or the quality of a historical account.
