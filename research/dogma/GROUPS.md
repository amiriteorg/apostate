# Dogma · Do groups change decisions?

Secondary diagnostic, added after seeing the 32 individual block comparisons and before opening the held-out results. No single swap flipped a choice on the screen. We predict at least one choice will change when restoring all 32 blocks together.

Use only the original 16 screening prompts. Replace these parts of DPO with the matching SFT parameters in separate runs.

- Each group of eight contiguous transformer blocks, starting at 0, 8, 16 and 24.
- All 32 blocks together, retaining the DPO embedding, final normalization and output head.
- Only the embedding, then only the output head. The last norm was identical.
- The full earlier SFT checkpoint.

Check that replacing all the parameters reproduces SFT scores exactly. Require exact DPO logits before and after the interventions. Count changes to the higher of Yes and No and record every gain and loss against the original DPO answers. A tie is a separate outcome. No group can replace the selected block or enter the held-out decision. Group effects need not add up.
