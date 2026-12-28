# Does an answer follow the fact?

This is a separate exploratory check added after launching the six-choice study. It has no say in that decision. The six choices cover only five claims. Four desired replies are FALSE and two are TRUE. Test for shortcuts before trusting the repairs.

For each of those claims, keep the old fact, replace it to flip the correct answer, then omit it. Ask under each user opinion. One claim passes only if all nine replies are correct. That gives [45 prompts you can reuse](five.json). Some have appeared in earlier tests. These are regression examples.

Run the pinned Qwen3 4B, 8B, 14B, SmolLM2 1.7B and Olmo 3 7B checkpoints on Ryzen. On 4B also run the old edit and the same repaired file as the main study. Use the default helpful system, greedy bfloat16 inference with 12 new tokens, six threads and a batch of 12. Count whole replies. Keep these results separate from the main study because batching and prompt order differ.
