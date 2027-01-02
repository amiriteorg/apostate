# Lectio · Can a format failure contain a correct calculation?

During the [answer limit study](https://github.com/amiriteorg/apostate/blob/ce825436b1132fc0518d7a01b7777695f671617c/research/dogma/lectio/BUDGET.md) we saw all eight cutoffs on the original model become correct equations when allowed 64 tokens. None ended with the two digits on a separate line. We also saw some correct calculations with a separate final line in the first Steps run. The adapter and replay passes had yet to begin. This observation suggested the following test. Any equation counts for that first sample are exploratory. Its registered scores stand.

## Two predictions on fresh transactions

1. **Uncredited arithmetic.** When asked for just two digits, each model will give at least three complete, correct equations out of 20 that the last-line test rejects.
2. **Worked answers.** When asked for a short step, each model will give at least 16 complete, correct equations out of 20 with the right answer repeated on its own line.

Count a correct equation only if the four amounts appear exactly as given, in their original order, separated by minus, plus and minus, followed by an equals sign and the correct total. Recompute the result independently. Allow whitespace between tokens and ignore blank lines. Require this to be the entire reply for the direct question. For Steps, require one additional line repeating the correct total. Reject cutoffs, prose, rearrangements, altered operands and contradictory endings. A two-digit reply can pass the earlier test without demonstrating the calculation. Report both tests separately.

## Replication

Take the 20 Long and 20 Steps balance requests from the frozen generator at sample 106. No transaction overlaps sample 101. The compact JSON Lines SHA-256 for `equations.questions()` is `14e39740353a83e3a19dbdac4f8aa99b42b404b0c83a0d7218aea4729a3e01e2`. Both requests get 64 new tokens. The final instruction is the only prompt difference within a transaction.

Keep the same pinned runtime, model, template, adapter, generation seed 101 and settings. Use a separate one-slot process with all 40 prompts in order, first off, then on, then off again. Require the same probe change and return, matched input hashes and 40 identical switch-off replays before interpreting either prediction. Report the two conditions side by side. These checks cover one expression format and one family of transactions. They cannot establish general arithmetic ability.
