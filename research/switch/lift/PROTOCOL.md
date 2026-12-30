# Does lowering a score cause the capitalization errors?

We designed this follow-up **after** seeing the laptop run and the Ryzen preview in the [first study](../PROTOCOL.md). It cannot change that study's decision. Before collecting follow-up answers, freeze this [program](../../../switch_lift.py), [24 new names](cases.json), [456 prompts and keys](prompts.jsonl), [hashes](inputs.json) and [input sequences](tokens.json).

## Change one operation

Reuse the exact same fitted file and the same Qwen3 checkpoint. Let d be the edit's predicted change in the yes minus no margin. The first edit adds d/2 to yes and subtracts d/2 from no. The follow-up adds max(d, 0) to yes and max(−d, 0) to no. This keeps the same difference in exact arithmetic while raising both scores relative to all other tokens by |d|/2 compared with the first edit. Rounding to bfloat16 may change a close decision. Keep all other tokens available. Do not normalize the generated text.

Run the original, simpler line wording, original edit, new edit and restored model on Ryzen and the RTX laptop. Use all four questions for each of six new groups. Each batch contains all 24 questions with one combination of pairing, line reversal and option order. Retain the eight versions, full greedy decoding and lowercase rule. Each pass has 192 chats. Include 48 new arithmetic prompts and 24 new copy prompts on all four person passes, giving 1,248 chats per machine.

## Decide separately

The narrow prediction is fewer capitalized yes or no answers on the 192 name prompts with the new edit than the original edit, without losing any previously correct name answer from that edit. Require both machines. Also report complete questions, every regression, arithmetic and copy losses, other invalid answers and token restoration.

For practical use keep the stricter standard. On **each machine**, gain a complete question over the unmodified model, lose none, gain accuracy, introduce no invalid answers, beat the line wording on complete questions, lose no correct arithmetic or copy reply and restore all 264 original sequences. Require at least one shared newly complete question. These six groups are a small follow-up within one template.
