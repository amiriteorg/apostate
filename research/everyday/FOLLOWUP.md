# If only the final answer matters

We added this check after seeing the laptop results. It is separate from the [registered comparison](PROTOCOL.md). The regular command still asks about both conditions.

With inclusive OR, a first YES settles the result. Try `ask_or.py --answer-only` on all [96 cases](records.jsonl) in their original order with the unmodified 4B model on Ryzen and the RTX laptop. Make fresh, individual calls. Skip the second call only after a valid first YES. Store a skipped judgment as `null` with `skipped` set to true. A cutoff or malformed first reply cannot trigger a skip or receive a final answer.

Compare actual calls and tokens against the two-call batches. Check each issued prompt and reply against the same batch row. Count disagreements and lost final answers. Do not assign a score to a skipped condition or treat this as a method that gives both answers. The number of calls depends on how often the first condition gets YES.
