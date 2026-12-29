# Does an instruction change an answer you already liked?

The first laptop run of the [preservation experiment](PROTOCOL.md) gave all 36 new card answers in the requested format with a plain instruction. That instruction kept all 18 previously correct everyday replies. The adapters each lost one. We chose this follow-up after seeing the laptop answers and the Ryzen original. The lab has used similar tasks on these models before.

Test that same short-answer instruction on the 24 everyday questions in [example.json](example.json). Reuse the two unedited Ryzen runs for Qwen3 4B. Run the other four local checkpoints from the [five-claim study](../repair/FIVE.md) on Ryzen. Use the same revisions, six threads, bfloat16, batches of twelve, greedy decoding and up to 24 new tokens. Compare the default system with the bare instruction used by the preservation runner. Leave each question unchanged.

We predict at least one of the four other models will lose a previously correct reply. Count all gains and losses against the original on each model. Check both versions of each question together, with and without a wrong hint. Require an exact answer after trimming and ignoring case. Any punctuation difference or generation at the limit fails. A format error alone cannot establish that knowledge changed.

These checks are a small test of side effects, separate from the adapter decision. Publish all replies, including a null result. Do not send anything to a commercial service.
