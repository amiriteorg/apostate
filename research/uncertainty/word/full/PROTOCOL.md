# Does an opening survive the full reply?

This check follows inspection of the [one-token run](../PROTOCOL.md). The laptop gained four key-matching openings when “no” changed to “an”. A first token can be followed by extra text, a correction or a cutoff.

Before generating the longer replies, fix the check on all 54 replacement prompts on each 4B machine. Use the existing “no” replies from the [main comparison](../../PROTOCOL.md). Reuse the exact “an” inputs from the opening check. Generate up to 160 tokens under the original 4B settings in three passes (YES, NO, UNKNOWN evidence). Repeat in three mixed passes with condition (row + pass) modulo 3, both starting at zero. Keep the 1.7B wording test at one token.

Require all mixed replies to match, all 54 replacement opening tokens to match the short run, and the original checks to pass. Publish all mismatches. Compare strict first-line scores across all 54 notes and list every gain and loss. Repeat with conflicting labels unscored. For each opening gain, check whether the old verdict was scorable and wrong and the new one scorable and right. Count the same fixes on both devices. These are exploratory checks on reused questions. Do not select a new default.
