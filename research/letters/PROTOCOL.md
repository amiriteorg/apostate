# Does the answer survive a change of labels?

Freeze the [program](../../letters.py), [24 new records](cases.json), [model and question hashes](inputs.json) and exact input IDs for [Qwen3 4B Instruct 2507](q4-inputs.json) and [SmolLM2 1.7B Instruct](smol-inputs.json) before inference. Use the same Qwen3 checkpoint on Ryzen and the RTX 5070 Ti laptop. Run SmolLM2 on Ryzen. Treat the devices as replications on the same questions.

## Questions

Each list has two rows and two names for the same person. Ask about the alias. Change only the owner in the target row and ask again. In each version ask whether the row belongs to this person and whether it belongs to another person. The correct answer reverses with either change. Rotate the target row, name order and which version comes first. This gives 96 balanced questions. Test 24 sums and 24 comparisons of two words separately. These checks are balanced too.

## Four encodings and a simpler way to answer

1. Ask for A or B. Assign A to yes, then assign B to yes. For each mapping, state yes first and no first. One question now has four encodings. Each answer label is a single token on both checkpoints. At fixed meaning order, swapping the assignment changes just two tokens. At fixed mapping, reversing the definitions changes four.
2. Ask for lowercase yes or no directly in both orders. Convert the result to the desired letter in software. Each direct reply serves both mappings. There are two actual replies per question. Count each only once. The direct prompt is shorter and changes the instructions, so its score alone cannot isolate a cause.
3. Repeat the four letter prompts with the [previously rejected projection](../order/PROTOCOL.md) for that checkpoint. Use the pinned files without fitting or selecting strengths. This measures transfer from the old YES/NO template.
4. Remove the projection and repeat every original letter prompt. Compare all generated IDs, including stops.

Use independent chats, greedy bfloat16 batches of 24 and a 12-token limit. Keep all replies. Trim whitespace, then require exactly A or B, or exactly yes or no for direct prompts. Failures, cutoffs and other text count as errors. Also score ignoring case as a diagnostic only.

## Measures and decisions

* At fixed meaning order, compare the two assignments. At fixed assignment, compare the two orders. Count the pairs that change decoded meaning, give two right answers, give two wrong answers or contain an invalid reply. Separate the two comparisons. A raw letter changing with the key can preserve meaning.
* For each mapping, require both orders correct on the same question. For the primary outcome, a list passes if all eight replies are correct across both owners, both questions and both orders. Report the two mappings separately alongside the direct method. Also count lists passing both mappings. Record gains, losses and all invalid replies by ID.
* For a method to pass on a run it must gain at least one complete list against each original mapping and lose none, with no drop in total row accuracy. It must introduce no invalid replies and lose no correct arithmetic or word comparison. Match the direct response to the same meaning order for each comparison. Require exact recovery for the projection. Report actual calls and unpadded input and generated token counts for one mapping, independent of the four-way audit.
* Recommend a method for Qwen3 only if it passes on both devices with a common newly perfect list under both mappings. Require SmolLM2 as well for a cross-family recommendation. Report failed attempts. The sample covers one template and two small control tasks. It cannot measure general reasoning or guarantee behavior on unrelated questions.
