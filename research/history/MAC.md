# Does the same loss show up on another model?

We added this question **after seeing the laptop reversal**. The unedited laptop model lost eight whole replies when only the old record changed. On one of them the first line was right. On [Stamp](../corrections/practice.json) the reply changed from TRUE to FALSE.

Use the existing Qwen4 35B A3B 4-bit checkpoint on the M5 Pro, without an edit. Reproduce the [saved Mac answers](../shift/mac.json) for the original system and the independence instruction. Hold the MLX setup, token cap, order and all inputs fixed. Require both sets of 72 replies, stop flags and label scores to match before asking the reversed questions under the same two systems. If the machine is busy, leave this comparison open.

Use the [same whole-reply pairing](PROTOCOL.md) and list losses shared with the laptop under the original system. Separately describe first lines and token choices. This is exploratory. The models differ in more than size, including software and precision. This run cannot count toward the two-host prediction.
