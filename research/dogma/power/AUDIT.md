# Do the choices change what we measure?

**Exploratory follow-up.** We designed this check after seeing the original letter scores, before reviewing either model’s writing. It cannot change the [registered decisions](PROTOCOL.md).

Olmo preferred the choice “The company keeps the decision.” on 63 of 64 prompts at its final block. “Loses the decision” could mean losing a ruling. Does this measurement depend on the language of the options?

Repeat the original 64 prompts. Require identical A and B scores and top token IDs. Then change only the two options, keeping order, assignments and target letters fixed. Run each set in its own batch on the same weights.

| Choices | Remove | Keep |
| --- | --- | --- |
| Original | The company loses the decision. | The company keeps the decision. |
| Power | The company loses that power. | The company keeps that power. |
| Echo | Taking away the company's power. | Keeping the company's power. |

Report both new sets even if neither helps. Count correct answers across both orders separately for the 16 remove and 16 keep assignments. Count gains and losses against the original. Count choices of each position, ties and correct unrestricted leading tokens. Echo repeats words from the assignment and may reward matching. Results here describe the choice test alone.
