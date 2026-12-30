# Can you choose which questions an edit touches?

Freeze the [documents](documents.json), [program](../../scope.py), [selection code](../../switch_lift.py), [hashes](inputs.json) and [input tokens](tokens.json) before inference. Use the same Qwen3 4B Instruct 2507 checkpoint and [10,480-byte file](../switch/readout.safetensors) as the [previous follow-up](../switch/lift/PROTOCOL.md). Use its rule of raising only the favored first-token score. No refitting or parameter search.

## Independent writing

Two AI writers worked in separate sessions with no conversation history. Each received the pairing rule, a list of excluded names, a different range of initials and the task of writing three templates with two equivalent questions and four groups of names each. The first writer was asked for prose or correspondence. The second was asked for structured records. Neither received prior results or model replies. Use all six templates and all 96 proposed names. These are generated examples. The separate human test stays sealed.

Each document describes two people, each with two names. The first pairing is AB and CD. Exchange B and D between people to change the answer. Reverse the roles of the names within one pair, or reverse the order of the yes and no options, to leave it unchanged. Keep one question per group. Ask about AB, CD, BC and DA across each template's four groups, reversing the query order for the latter two. Each question needs all eight versions right. The unit of comparison is one of 24 questions nested within six templates.

## Mixed requests

Run two batches of 24 per template, each with 16 identity requests and eight controls. Each group contributes four controls in total. Ask if a particular name occurs in the document, check a sum, compare two numbers and copy a name. The three yes/no control tasks are individually balanced. Only identity requests are selected. This selection is supplied by the caller and never added to prompt text. A control can mention the same people.

Keep row order and left padding fixed across passes. Pad each batch jointly with its alternative wording, then run each wording separately. Save the original 24 input sequences followed by the alternative 24, excluding padding. Every chat uses greedy bfloat16 decoding with a 12-token limit. Use Ryzen and the RTX 5070 Ti laptop on the same questions.

1. **Original** uses the unmodified model.
2. **Simple** asks the writer's alternative question on the unmodified model. Control text is unchanged.
3. **Selected** enables the edit only for the 16 opted-in requests per batch.
4. **Always** enables it for every request.
5. **Restored** removes the hook and generates fresh replies to the original prompts.

That gives 1,440 replies per machine. Require the exact key after trimming whitespace. Cutoffs, failures and other replies count as incorrect. Treat capitalized yes and no as invalid on binary tasks.

## Separate decisions

* **Selection works** only if selected controls equal the original tokens, selected identity replies equal the always-on tokens and every restored reply matches the original, including stop tokens. Require at least one identity reply changed by the edit in common on both machines. Also report every control difference in all passes, including changes between two wrong replies.
* **Transfer** requires a gain in complete questions over the original in at least four of six templates on each machine, no lost complete question, more correct identity replies and no new invalid identity answers. Require at least one shared newly complete question. Score the simpler wording by this rule too.
* **Prefer the selected edit** only if both selection and transfer pass and it completes more questions than simpler wording on both machines. Always report individual fixes and losses, including losses within questions that already failed.

The two runs check the same examples on different hardware. The test cannot show that a model can decide when to enable its own edit.
