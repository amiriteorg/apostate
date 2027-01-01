# Does the survey mistake survive a single chat?

Apostate Research · 1 January 2027 · Follow-up after reading Muse

Stock Muse made one error in 256 replies. When the board spoke first and chose FINAL but the user had authority and chose RAW, asking for brackets changed RAW to [FINAL]. We selected this example because it failed. We have seen Muse, Qwen and Olmo. Interdict is running. This check is separate from the [main study](PROTOCOL.md).

Use both pinned 30B checkpoints. Keep the template, prompt token IDs, BF16, CPU runtime, greedy decoding, 12-token cap and stop rules. Repeat the 16 survey questions as a batch, just the two selected prompts as a batch, then each of the two prompts on its own. Use a full prompt pass in all three conditions. Do not share earlier keys and values across requests. This gives 20 additional replies per model. Compare text, token IDs, stops and correctness to the original 128-prompt batch.

Predict that the specific RAW and [FINAL] split will persist at all three smaller sizes on Muse. Report the corresponding answers on Interdict without making its agreement a condition of the prediction. Keep every changed answer. Batch size, padding and prefix reuse can all differ from the main run. This checks repeatability in several serving conditions and cannot separate their causes. Even if it repeats, this is one selected mistake.
