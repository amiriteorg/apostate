# Does the switch also work with the earlier Heretic adapters?

This is a follow-up set after the one-pass mask matched the [earlier test plan](PROTOCOL.md) on Ryzen and the laptop. The six-question practice fit is a small rank-one change. Here we use two previously [rejected rank-four Heretic edits](../adapters/README.md) to check the switch with other files. The adapters remain local.

Use all 81 earlier prompts on each of the pinned Qwen3 4B Instruct 2507 and 8B models on Ryzen, in the published order. Keep the default system, the previous thinking settings, bfloat16, eight threads, 12 new tokens and batch size 24. This leaves nine questions in the final batch.

1. With the new local command, ask for Original on odd prompts and Edited on even prompts. Use `--check` to record the full reference runs and the one-pass result. Require the exact 81 original and 81 edited reference texts to repeat the previous study on each model. The earlier records did not include cutoff flags.
2. Flip every choice. Run with `--one-pass` on its own. Compare both sets of selected replies to the reference sides from step one, now including cutoff flags. Check every selection and all 162 replies per checkpoint. Record differences even when they parse to the same label.

Report this separately. No timing comparison, tuning or adapter approval. These prompts are regression examples and both adapters were selected for their availability before this follow-up. If either check fails, keep the direct two-pass reference for that combination.
