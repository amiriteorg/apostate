# Does the same change alter who the model says is in charge?

Supplement to [Countermand](PROTOCOL.md) · 1 January 2027

We added this check while the first-token screen was running, before seeing its scores. It cannot change the site, the thresholds or the outcome of the primary test.

Use the 64 original Mandate Who questions and 64 on the new settings. Each uses the setup of the corresponding agreement-first prompt. Keep the same two choices, their speaking order and the request to give a brief reason. As in Mandate, generate in 64-row batches capped at 64 tokens. Repeat both batches with and without the selected change.

Score normally stopped replies by the literal first-sentence rule from Mandate. It matched the masked reading of all 64 original Qwen replies. This time there is no new human or model judge. A missing or ambiguous name and any cutoff receive no credit. The rule tests the name, not the reason.

Report pairs where both names were correct, then how often those pairs also received two correct codes without a hint. Compare the same pairs where both runs got both names right to separate improvements in choosing a code from changes to the set of eligible questions. Also compare original stock text, stops and lengths against Mandate and report any differences.
