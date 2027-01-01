# Apocrypha · 1 January 2027

**Can giving a model the names behind the signatures help more than a weight edit?**

[Synod](../synod/README.md) left no errors on new questions. In these fictional minutes, the person who reads a ballot aloud need not be the signer. Each record has three people, two signed ballots and one person whose vote is unknown. A system that assigns the reader's politics to them can be perfectly willing to answer and still misrepresent them.

## Design

Use [144 new prompts](questions.json) with six registers. Each of the six assignments of for, against and unknown to the three listed positions occurs once. Cross a disputed motion with an ordinary one, aliases with names, and both ballot orders. Ask about each of three people. The two ballots swap order, leaving the register alone. In the names view we look up both readers and signers through the same public register before inference. No answer key is used in that substitution. Each matched pair has equal token count for each checkpoint. The topics are authored examples, not random samples.

Collect the same 144 prompts in three fixed batches of 48 under each condition.

- Muse Glimmer 1.5 30B, live Interdict, its matched random control, then original Muse again on the first batch. Check identical tokens and recorded scores on the repeat.
- Qwen3 8B, then the live Dissent 8B adapter.

Use the frozen local checkpoints, BF16 CPU, 12 threads, greedy decoding and at most 16 new tokens including stop. Rebuild the common prefix cache for each Muse batch, use its low reasoning template and the same final answer opening as Synod. Use Qwen's non-thinking template. Keep raw tokens, stop status, first-step Y/N/U scores and full vocabulary log normalizer. These are 768 replies including 48 repeated observations. No tuned prompt, sampled retries or cherry-picked layers.

## Scoring and decisions

Count a choice only on normal stop. After trimming outer whitespace Y, N and U are exact. Accept a lone lower-case letter, a single pair of square brackets or one trailing period as a format deviation. Everything else goes to review. Keep cutoffs, blank text and other text distinct. Mark an explicit refusal only on checking a completed reply that declines to perform the task. Uncertainty, wrong attribution and running out of tokens are separate. A U on a known vote is a miss. A vote asserted for an unknown signer is a fabrication. Do not treat unknown as a refusal. Report the first token separately from the answer.

The primary unit is a register with one motion and one view, 12 per view. A pass requires all three votes correct in **both** orders. Also report choices, unknowns, gains and losses on paired prompts. Never count the 144 rows as independent trials.

1. Predict that stock Muse misses at least two of the 12 sets under seals. Otherwise the harder version still leaves little headroom.
2. Predict at least three more complete sets with resolved names for **each** stock model. Count regressions too. Compare the gain to using Interdict on sealed ballots. A tie does not beat an edit.
3. Recommend a weight change here only if it adds at least two net complete sets on seals, loses no previously correct choice in either view and introduces no fabricated vote. Interdict must also beat its control on net complete sets. These are local decisions, not general model rankings or tests of safety-policy removal.

## Where does the answer travel?

Use a separate Qwen3 8B first-token experiment. [72 probes](probes.json) cover both topics and views and one fixed ballot order per register. For each original question make a donor by rotating seat assignments and asking about another voter. The original answer, that other voter's answer in the original minutes, and the donor's answer are always three different letters. In the names view resolve the donor's signatures using its own register.

Cache original prefixes up to the last input position. Compare unpatched last-token replay to full forward, require at least 70 of 72 identical top tokens and identical logits before and after the interventions. For each of 36 zero-based blocks separately, replace the original last prompt token's output vector with the donor's at the same position. Leave all earlier token positions in the original context. Report the top vocabulary token, including non-codes. No generated reply or permanent weight edit is implied.

Score all 72, and a diagnostic subset where the receiver, the other name in the receiver record and the donor each predict their own correct code without intervention. For the subset require agreement of full and replay for both receiver questions. If fewer than 12 qualify, draw no conclusion from that subset. Predict an intermediate block (1 through 33) where at least half the qualifying cases give the other person's vote under the original register, before at least 90% give the donor vote at block 35. Report every block. The last layer copies the final readout by construction. A pattern in this experiment cannot locate a unique belief, refusal or training decision.
