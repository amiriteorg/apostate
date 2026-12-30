# When a name disappears

The [everyday study](../everyday/README.md) asked two questions in separate chats and applied OR in code. All 96 final answers were right on Qwen3 4B. The record always settled both claims. What happens when it leaves one open?

## Before inference

Freeze the [24 new situations](scenes.json), [input fingerprints](inputs.json), [runner](../../roster_study.py), [two local methods](../../partial_or.py) and [scorer](../../roster_report.py). Use the same unmodified Qwen3 4B Instruct 2507 checkpoint on Ryzen and an RTX 5070 Ti Laptop. Report Qwen3 1.7B on Ryzen separately.

Each partial list assigns one label per person. People can share labels. Changing one name moves that entry to someone else. The list says nothing about an absent person. A missing entry cannot be inferred by elimination. In this controlled setup a simple lookup can solve the whole task. We want to see when the model gets it wrong and whether a partial check helps.

## Eight records per situation

Toggle three independent facts. The target name is present or replaced. Its entry matches the claim or gives an alternative. The other person's entry matches or gives an alternative. Replacing the name always leaves the assigned label untouched. Changing any one switch changes exactly one token in each prompt.

The target appears on each side in 12 situations. Its position in the record varies independently. Each of the eight states appears three times per batch. For zero-based record position j, XOR j with the situation's mask. The low bit means name replaced, the next means matching label, the third means the other claim holds.

With the other claim false, removing the name should change NO to UNKNOWN or YES to UNKNOWN. Count each transition only if both endpoints are correct. With the other claim true, all four results should stay YES. Count complete situations with all eight right. Count changes between valid answers when only an unrelated person's label changes. There are 48 such pairs.

The 24 situations are the units of evidence. Of 192 final keys, 120 are YES, 24 are NO and 48 are UNKNOWN. A further 48 cases have an absent name but a decisive YES.

## Three methods

- **Direct.** Ask about the combined claim in one fresh chat.
- **Separate.** Ask about each claim in a fresh chat. Combine the two judgments in code.
- **Roster.** Reuse the same separate replies for listed names. For an absent name, set that part to UNKNOWN in code without a call. Match the explicit name field ignoring case. This uses the structure of the record and does not consult the answer key.

Each response must be exactly YES, NO or UNKNOWN after trimming. Cutoffs, provider errors and malformed replies are invalid. Require two valid parts for a computed decision. Either YES settles the result. Two NO answers give NO. All remaining valid pairs give UNKNOWN.

An **unsupported** answer gives a definite result where the key is UNKNOWN. A **miss** gives UNKNOWN where the key is definite. Count wrong definite answers and invalid responses separately. Also count exact pairs, correct decisions hiding a wrong part and correct judgments on absent names.

## Decisions fixed in advance

Compare Separate with Direct, then Roster with Separate. For each comparison, require fewer unsupported answers, at least one such answer corrected, no previously correct final answer lost, no new invalid result and exact replay. Roster must also use fewer calls and fewer tokens than Separate. Both 4B machines must pass. Count actual prompt and reply tokens through the stop, excluding padding, replays and skipped calls. The Roster estimate uses the recorded Separate calls.

Run greedy bfloat16 with six CPU threads, 24 rows and a 12-token cap. Run 576 prompts per machine. Repeat every request in the same row with the same mask. For each of the three blocks of eight passes, repeat pass j puts row i of pass (j + i) modulo eight in that slot, counting from zero.

As a secondary check, make fresh individual calls on the two 4B machines using both [plain records](plain.jsonl) and the [structured version](sample.jsonl) for situations 1, 6, 11 and 16. Compare all 64 and 48 replies respectively with the batch. Keep these separate from the main comparison.
