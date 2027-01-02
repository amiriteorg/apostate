# Would we blame a model edit for a cache effect?

Apostate Research · Lectio · 2 January 2027 · Registered before collection

In [two earlier samples](REPEATED.md), adding Iconoclast to Muse changed ten grades. Seven correct answers became wrong and three wrong answers became correct. We reproduced those changes with prompt reuse off. In [a separate test](RANKING_RESULTS.md), a repeated list changed just by reusing the prompt. Here we vary the adapter and the cache setting together.

## Questions fixed in advance

Keep **every** request whose correctness changed in samples 111 and 112, in published order. Add both requests for the whole finish order of race 12 in sample 118. Those two lists have the same key. On the description ending with first and second we saw stable answers. On the one ending with third and fourth we saw different wrong lists. The fifth bib was wrong on the fresh answer and correct on the cached repeat for Ora. Use that single position as a known test of a misleading comparison. Keep the two controls out of the ten earlier changes.

The SHA-256 of `ex.encode(stability.panel())` is `9459bd819502d9e26574fc4f46d9f3928b9eae559c8a88ed8a4b5654647ed3c1`. It fixes the questions, prompt and rendered input hashes, order, original grades, keys and limits. The model sees only the prompt.

## Two processes, opposite orders

Use [the same pinned Ora weights and Iconoclast adapter](RETENTION.md), llama.cpp b13845, 14 CPU threads, one slot, greedy decoding, seed 101, low effort, fixed date and final-answer prefix. Allow 24 generated tokens. Render and tokenize the input with the model’s own template and send the IDs. Begin each adapter condition with the published one-token lemon probe with reuse off.

1. In a new process run the panel first with Iconoclast off, then on. For odd-numbered questions in the panel, process the whole prompt, repeat with reuse on, then process the whole prompt again. For even-numbered questions use two fresh requests followed by a repeat with reuse on.
2. In a second new process run Iconoclast on, then off. Reverse the question order and swap the two sequences for each question. Every repeat with reuse on immediately follows a fresh request with identical input and adapter.
3. Save four fresh and two cached answers for each question in each adapter condition. That is 144 replies plus four switch probes. If a process stops early, preserve its partial stream outside the comparison. Use the first uninterrupted stream for that direction.

Check that each probe repeats exactly for the same condition and changes when the adapter switches. Require exact agreement on rendered input hashes with the original sample, identical token IDs by hash and length across conditions, zero reused tokens when disabled, positive reuse when enabled, and total processed plus reused equal to input length. Withhold the comparison if those checks fail.

## Predictions and scoring

1. **Fresh.** All seven losses and all three gains recur across all four fresh answers per condition, using the original strict integer and JSON grader.
2. **Reused.** All ten changes also recur on both cached answers per condition.
3. **Controls.** With the adapter off, both race descriptions reproduce the complete lists observed on Ora in the earlier cache test, including the changed fifth bib on the second description. Compare text, stop reason and generated token count. We make no prediction for the edited lists.

Call a grade change repeated only when every base grade and every edited grade in that mode match their respective original grades. If grades differ within a mode, show the disagreement and withhold that direction for the question. Report any text, finish or generated-length variation separately, even if the grade stays the same. For the controls show the full order and fifth bib separately. A list must be a complete permutation of the five bibs after a normal stop.

Compare matched conditions first. Show what a fresh base versus a cached edit, or the reverse, would have implied. A disagreement calls for a rerun under matched conditions. These hand-picked cases test reproducibility. They cannot estimate how often edits or caches affect arbitrary questions.
