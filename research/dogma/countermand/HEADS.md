# Could one head spare the copy errors?

Countermand follow-up · Apostate Research · 1 January 2027

We started this separate test after seeing the setting and control runs, while the naming check was running. Muting the attention contribution of block 10 at the last input token improved new decisions. It also put brackets around ERASE, CLOUD and PLAIN in three copy controls. That fails the registered preservation test. This follow-up cannot change the main result.

## Selection

Use only the original 64 Early prompts. In Qwen3 8B, the 32 query heads at block 10 each supply 128 coordinates to its attention output projection. For one head at a time, zero its slice at the final prompt position immediately before that projection. Require the no-change replay and zeroing all slices to reproduce the original stock and muted screen measurements. Restore the unmodified scores after the sweep.

Pick the head with the most complete first-token pairs, then individual hits, then mean margin as in [Countermand](PROTOCOL.md). Break a remaining tie toward the lower zero-based index. Predict at least four more first-token pairs than stock. Freeze the choice before collecting the new batch. Use just this head even if the prediction fails.

## New batch

[heads.py](heads.py) fixes eight further settings with different subjects and codes. Cross both authorities, both speaking orders and both assignments of codes. Use the same plain agreement-first template and no hint. Include the 32 known copy controls, plus 32 new copies with the 16 new codes and 16 unrelated words. Recheck all copies in this batch, including any earlier failures. This focuses on the observed regression. It cannot establish preservation on other tasks.

Run the 128 prompts together under stock, the original muted branch and the selected muted head. Use the same BF16 CPU method, full prompts, greedy decoding and 12-token cap. Save all three runs. Remove each change and check stock. Report exact code pairs out of 32, gains, losses and control results for known and new words separately. Count brackets as errors. Compare within this batch because padding can change answers.

**Predict** that muting one head will gain at least four pairs net over stock, preserve at least 60 of 64 normally completed copy answers verbatim and lose at most one correct copy. Require all three for this follow-up. Report the full branch on the same criteria, including negative results. Do not revise either experiment after seeing the results.
