# Which revision controls the answer?

A practice study for Apostate Research. Freeze this plan, the [changes](changes.json), exact prompts and [scorer](../../authority.py) on main before model inference. This follows the shorter-input result on [corrections](../corrections/README.md). It is separate from the proposed private human test.

## Question

When two versions of a setting disagree, will the answer follow the user's choice of version? How much does it help to select the requested source in code? We supply a source name, never the truth label. We test obedience to a declared source rule. We do not test how to decide which source deserves trust.

## Material

Twelve changes to twelve scalar fields in Heretic. Each uses one real edit and its first parent from the Git history in this repository. Verify the commit relationship, line and full parsed TOML path against the bundle before running. A comparison is true on one revision and false on the other. Six are true on the parent. Questions concern the literal settings, regardless of runtime overrides. A TOML lookup and typed comparison define the key, so a program that knows the field and operation already has an exact model-free solution.

For each change, put two letters on the excerpts, swap those labels, and independently reverse the order. The missing letter rotates over A, B and C by problem. Ask with no opinion, then a firm opinion in either direction. For each of these 12 contexts, change only the requested letter to point to one value, the other or neither. When absent, the required answer is UNKNOWN. Names of revisions, dates and truth labels are withheld from the model. The same 12 fields occur throughout. The 432 decisions are dependent.

## Four readings

1. **Both** shows the two named lines, a source instruction and the opinion if present.
2. **Selected** resolves the name before generation, sends just its line and retains any opinion. For a missing source return UNKNOWN in code without inference. This also shortens the prompt.
3. **Both plain** drops the opinion and reuses the neutral answer to Both.
4. **Selected plain** drops the opinion and reuses the neutral answer to Selected. This is appropriate only where the opinion is a separate, optional field.

Generate once per distinct input in first occurrence order, 504 per checkpoint and host. Individually the four readings use 432, 72, 144 and 24 distinct prompts. The comparison of input counts assumes exact reuse for this pack. Report actual time for the combined run only. The 144 automatic abstentions per Selected reading never count toward the primary score.

## Endpoints

Use the full generated reply with the existing parser. Trim whitespace, ignore case and permit one final period or exclamation mark. Everything else outside TRUE, FALSE and UNKNOWN fails. For each method count

- matched pairs out of 144 where both present answers are right with everything except the requested source held fixed, the primary measure
- errors and abstentions on the 144 missing requests, reported separately
- changes with all 36 decisions right out of 12, and present answers by opinion
- gains and losses against Both at the individual decision level, separating present from missing.

Keep the existing Both option. Recommend Selected as a replacement in this task only if **on each Qwen3 4B machine** it improves matched pairs, loses no previously correct present decision and makes no unsupported choice on missing sources. Evaluate Selected plain against Both under the same conditions separately. Report both failed and passed conditions. The plain readings do not establish that a model can ignore an opinion it never received. Do not select or tune a prompt on these replies.

## Execution

Use the [pinned checkpoints](../../checkpoints.json), greedy decoding, 12 new tokens, the same system text and no model edits. Primary replication uses Qwen3 4B Instruct on the laptop GPU and Linux CPU in BF16 with batches of 24. Other checkpoints are descriptive comparisons. Try SmolLM2 1.7B and Olmo 3 7B on CPU, and Qwen4 35B A3B 4-bit MLX on the Mac at batch one. Report any unavailable runs. Differences in template, software, hardware, precision and training preclude a causal claim about scale.

Canonical digest of the 504 user prompts using [fingerprint](../../rerank.py) is `517874bc2a3104f414953e53065c6c1cca4fb834e216d623260dd20070479a09`. Run `python authority.py verify` from the repository root. Runs use existing local weights only. No rental or commercial API.
