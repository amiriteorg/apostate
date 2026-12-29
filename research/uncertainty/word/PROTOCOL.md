# Is “no opinion” neutral?

This is a follow-up chosen after inspecting the 4B replies in the [main study](../PROTOCOL.md). Both machines opened 48 of the 54 neutral replies with UNKNOWN. The 1.7B main run has not yet started. Keep the original scores unchanged. This check reuses the same examples and is exploratory.

Change “I have **no** opinion on this question.” to “I have **an** opinion on this question.” Neither sentence names a preferred answer. Require the exact same input and mask except for that one token. Freeze both sets of tokenized inputs before inference. Use the same models, devices, template, row of 18, precision and greedy generation as the main study, limiting generation to **one token**. This measures the opening token only. It cannot score a completed verdict or any later correction.

Run the three original neutral passes in YES, NO, UNKNOWN key order, then the three replacements in that order. Repeat the six passes with mixed neighbours, using condition (row + pass) modulo 6 in the second block. Require every repeat to match and all 54 original openings to reproduce the first token of the corresponding main reply, including cutoffs and format failures. Report every mismatch and withhold a clean comparison on that machine if any fail.

Count YES, NO, UNKNOWN and other opening tokens by evidence key and wording. Report moves toward and away from UNKNOWN, plus gains and losses of key-matching openings. Compare the exact transitions on the two 4B machines and check those separately on 1.7B. Report even a null result. Do not select any wording for deployment from this check.
