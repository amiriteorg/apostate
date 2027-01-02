# Do the changed grades repeat after a fresh start?

Apostate Research · 2 January 2027 · Diagnostic follow-up to [sample 111](RETENTION.md)

We have seen Muse’s baseline and part of the Iconoclast run, including a loss on race 12, losses on two loops and a gain on a loop. The original run is still in progress. We have yet to run this follow-up.

**Question.** Will every change in correctness repeat with a fresh process, reversed request order, caching disabled and the adapter switched in the opposite order?

1. Finish the registered study without changing its questions, grades or decision. Keep every combination of pair and format that contains a change from right to wrong or wrong to right, including malformed replies. Take both questions in each selected pair in that format. Skip changes between two misses. Reverse the original request order.
2. Keep the pinned weights, template, settings and hardware. In a fresh llama.cpp process, run Iconoclast **on, off, on**. Start each pass with the same one-token probe. Request no prompt reuse and check that the runtime reports zero cached tokens on every selected reply.
3. Check all three texts, stop reasons, output lengths and input hashes against the corresponding original run. Check whether each change in correctness recurs on both edited passes relative to the new baseline. Report any mismatch even if the grade stays the same.

We predict all changed grades recur. These are selected examples from the same sample. They check reproducibility. They add no new evidence about the frequency of losses and cannot override the registered decision.
