# Litany · Separate retrieval protocol · 1 January 2027

**Can a local search engine distinguish opposite votes on the same motion?** We chose this follow-up while the [generation study](https://github.com/amiriteorg/apostate/blob/f767bee33c91a61de6968c8b2fbf7e6b461d8b3a/research/dogma/litany/PROTOCOL.md) was running. We had seen some Muse and Qwen chat replies. We have no Litany retrieval results yet. Nothing here changes the generation protocol.

Strip the guide and final question from each generated prompt. Keep the motion, voters and both signed slips. For each of 16 vote records, use the 12 field permutations as queries. Search twice. One archive uses the original prose, the other uses the original fields. The only two candidates for a query are the same motion and people, in one archive style, with the original votes or both votes reversed. No query is an archive entry. The 192 queries and 32 archive records are shared by all three encoders. They yield 384 decisions per encoder. Retain all vectors.

## Encoders

Use [Qwen3 Embedding 0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3) locally with the [existing encoder and projection](https://github.com/amiriteorg/apostate/tree/f767bee33c91a61de6968c8b2fbf7e6b461d8b3a/research/embed) in float32. Compare the 1,024-dimensional vectors with their normalized [Apostate Concordance 128](https://huggingface.co/Apostate-Research/Apostate-Embed-128) projections. No fitting. Use six CPU threads, batches of 16, left padding, last token, unit length. Check the same task separately on the local Q8_0 build of Qwen3 Embedding 0.6B in Ollama 0.40.16, model digest `ac6da0dfba84a81fdbfbaf330198c33cd77c4cdfc53e8bc50eb581914a15621d`. Send the same query prefix and plain document text, 16 inputs per request with truncation disabled. Runtimes and tokenization can differ. This is a portability check.

## Scores

For each candidate compute cosine similarity with the query. A positive margin of correct over wrong wins. Margins within 0.000001 of zero are ties and fail. Keep the archive records fixed. As a second score subtract each candidate's similarity to a copy of the query where both vote directions have been reversed. Rank again. No information about the winning record is needed to form this second query. It does require a known way to reverse the facts. One extra query per lookup suffices. Here the reverse is already in the panel. Keep both directions together when counting fully correct pairs. They share inputs and are not independent observations.

1. Predict fewer ordinary cosine wins for split votes than for agreements in the float32 base by at least 12 out of 192. Reversing split votes exchanges who voted which way while retaining the same words.
2. Predict subtracting the reversed query improves the float32 base by at least 12 of 384, without lowering wins on agreements. Report both gains and losses.
3. Predict Concordance 128 retains at least 95% of the base's raw wins on the same individual decisions. Count retained wins directly, without offsetting losses against gains.
4. Predict the two Qwen builds agree on at least 90% of raw outcomes (win, tie or loss).

Report results separately by archive style, vote pattern and encoder. This is a deliberately difficult two-candidate ranking task. It does not estimate open-ended search quality. Release the data and any negative results.
