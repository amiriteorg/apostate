# Did the edit help or did the answer just finish sooner?

We saw the first [laptop data](gpu.json) before designing this check. On 57 of the 72 card questions the original response hit the 24-token limit. **All 23 gains** in single-value hits with the bare edit and all 16 with the citation edit came from those 57 responses. Neither instructed baseline hit the cap.

Rerun all 96 prompts with the same laptop, software, file, batches and greedy decoding. Set the limit to **128** new tokens. Run original, bare edit, citation edit and restored original, in order. Fit nothing. In each batch also decode the first 24 tokens separately. Demand exact agreement with every archived decoded reply and stop flag at 24, including unrelated questions. Require the whole long replay after removal to agree with its original too. Stop and diagnose a mismatch.

Count three things separately for each edit.

1. How many previously truncated replies now finish?
2. Of the original gains under the single-value check, how many are still gains on the longer replies? On how many did the original catch up? Predict that at least one original gain disappears for **each** edit.
3. At the longer limit, where did the edit gain or lose an answer compared with the longer original?

Use the [unchanged scoring rules](PROTOCOL.md). A long explanation can mention the other possible answer or negate a value. The single-value check cannot grade such reasoning. Show the full replies, including failures. This laptop diagnostic cannot change the original decision or count as a second independent experiment.
