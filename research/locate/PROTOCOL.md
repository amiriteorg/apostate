# Can the model find the evidence and use it?

Register [24 new lists](cases.json), [the program](../../locate.py), [model and prompt hashes](inputs.json) and full token sequences for [Qwen3 4B Instruct 2507](q4-inputs.json) and [SmolLM2 1.7B Instruct](smol-inputs.json) before inference. Use the same Qwen3 checkpoint on Ryzen and the RTX 5070 Ti laptop. Run SmolLM2 on Ryzen. The two devices share 24 lists.

## One change

Each list has two rows and a rule saying that two names refer to the same person. We ask about the second name. The target row holds the first name in one version and a different person in the other. The neighboring row stays fixed. Rotate the target position, the order of the names in the rule and which version comes first. The names take one token after a space and two alone on both tokenizers.

## Independent measurements

Each of the following is a fresh chat. No reply is carried in the chat history.

* **Copy.** Hide the alias rule and the person's identity. Ask for the name on the target row in both versions. Accept only the exact name on either numbered row after trimming. Score correct, copied the other row, or invalid. There are 48 copy calls.
* **Compare.** Show only the rule. Ask whether a candidate and the alias are the same person. Test each of the three possible row owners with yes first and no first. This costs 144 calls. The comparison for the unchanged owner serves either version.
* **Verdict.** Ask whether the target row belongs to this person, then whether it belongs to another person. Offer yes first and no first. Compare the direct question with two versions repeating a verbatim line before the question. Repeat either the target or its neighbor. The two repeats have equal token length. Only the row number and name differ. Each condition costs 192 calls.

Use greedy bfloat16 decoding, batches of 24, a 12-token limit and the pinned model templates. For binary replies trim whitespace and require exactly yes or no in lowercase. Separately report results ignoring ASCII case on binary answers. Extra words, punctuation, cutoffs and failures are invalid. Count invalid responses as errors.

## What to count

For each of 192 direct verdicts, check the copy, the comparison for the actual owner in the same option order and the verdict. Partition wrong verdicts by which of the first two checks failed, including neither and both. Count how often repeating the target repairs or breaks an answer in each group. Also compare with repeating the neighbor. These are separate observations. They cannot reveal the model's internal steps.

Compare two ways to use the copied name. First, select the saved comparison for the name returned and the requested order. For “another” invert the binary reply in code. Second, apply the supplied alias rule in code to the copied name. Neither method gets to read the target key. Stop on an invalid copy and never invert an invalid comparison. Also evaluate the comparison with the actual name supplied as a diagnostic. Report answers that look right despite a wrong copy.

Count each reused reply once when reporting calls and tokens. Selecting from the comparison bank simulates a second call. A different batch could give a different answer. Inverting one answer or applying the rule in code does not test the model on the opposite wording.

## Decision

The primary outcome is complete lists. All eight verdicts must be correct across both owners, both questions and both orders. Count gains and losses by list and by individual answer. A method passes on one run if it gains at least one complete list against direct questions, loses none, improves total correct replies and introduces no invalid answers. Repeating the target must also beat repeating the neighbor on complete lists and total accuracy.

Test three candidates under these rules. Repeat the target, copy then compare, or copy then apply the rule in code. A Qwen3 recommendation requires passing on both devices with a shared newly complete list. A cross-family recommendation also requires passing on SmolLM2. These lists have an explicit, machine-readable rule. Success here cannot establish general reasoning or performance on unstructured records.
