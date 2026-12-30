# Does capitalizing the answers matter?

The unedited SmolLM2 1.7B Instruct baseline returned NO on all 768 row prompts and all 48 arithmetic checks. Its tokenizer splits YES into two tokens and encodes NO as one. Before new generations, register this exploratory follow-up with the [questions](../../../order_case.py) and [input hashes](inputs.json).

Use the same unedited checkpoint, Ryzen, system message, template, batches of 24, bfloat16, greedy decoding and 12-token limit. Repeat the same 816 questions with “Yes” and “No”, then with “yes” and “no”. Preserve option order in each comparison. Exclude the copying task, which does not offer choices. Each alternative spelling is a single token in the prompt and as a standalone answer. On every prompt, the two new forms differ at just two token positions. Both are one prompt token shorter than the uppercase form.

* Score strict spelling after trimming. Separately count recognized binary answers ignoring case. Count failures, cutoffs, extra text and punctuation as invalid under both rules. Report row accuracy, all-four accuracy, arithmetic accuracy and counts of yes, no and invalid replies.
* Compare title case and lowercase by question ID. Count normalized verdict changes between two valid replies separately from changes in validity. A difference at fixed length shows that token count alone cannot describe this behavior. It does not isolate a cause.
* Keep this diagnostic separate from the [main decisions](../PROTOCOL.md). These are reused questions on one checkpoint. Do not select or refit the projection here.
