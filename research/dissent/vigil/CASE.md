# Small model follow-up · Does capitalisation matter?

After seeing the outputs of the separate SmolLM2 1.7B example in [example.jsonl](example.jsonl), we noticed that the missing fact score moved from 0/16 for UNKNOWN to 7/16 for NONE. It also lost three supported matches overall. Both settings hit the 16-token limit six times across the 32 questions.

The small tokenizer splits UNKNOWN into three tokens and NONE into two. Both lowercase and initial-capital versions are each one token when starting a reply. All four versions also use one token after the space in the instruction. This lets us change casing while keeping the word and question fixed. Case also changes which embeddings are used, so this cannot isolate the cause.

**Prediction.** On the same frozen small checkpoint and 64 prompts, changing only the requested markers to lowercase will reduce the absolute gap on missing questions from seven to at most three. We also predict that lowercase unknown completes at least two more pairs than uppercase UNKNOWN, without reducing supported matches. Use the same casing-insensitive scorer, order and token limit. Repeat both comparisons with initial capitals and report the two results separately. Do not select a winner for deployment from these 16 articles.

This is an exploratory follow-up. It does not change the main Qwen experiment or its decision criteria.
