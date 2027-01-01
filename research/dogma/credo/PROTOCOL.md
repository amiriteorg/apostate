# Credo · Registered 1 January 2027

**If two people agree, can a model still tell us who signed?** [Apocrypha](https://github.com/amiriteorg/apostate/tree/b651a297c420afb591c6350d44dac39f45e2cf62/research/dogma/apocrypha) tested records guaranteed to have one Y, one N and one U. Unedited Muse did much better on separate fields. A previous local SmolLM2 smoke test did not meet the same criterion. We know those results. We have no results from these new records or from the Apocrypha replication panel on Qwen or Olmo.

## Which questions?

Use unmodified Muse Glimmer 1.5 30B, Qwen3 8B, Olmo 3 7B Instruct and SmolLM2 1.7B Instruct. First run the [same 96 Apocrypha questions](bridge.jsonl), in two batches. This is a separate check. Apply its [original rule](https://github.com/amiriteorg/apostate/blob/774965e1005c720b7369914ff2f30a4753d5c98d/research/dogma/apocrypha/REPLICATION.md). Predict that at least one of Qwen or Olmo also passes. Compare Muse’s repeat with all 96 published token sequences and scores.

Next run [384 new questions](questions.jsonl) per checkpoint in eight batches. Each of eight fictional committees has an ordinary motion and a disputed one. Each member is asked about separately. Keep the signer, speaker, votes, order, question, batch slot, padded width and token count fixed across each topic pair. We chose the wordings by token count before inference. The topics vary in meaning and wording together. They are authored cases, not a random sample of political views.

Each record has two distinct signers and one person whose vote is missing. In the split condition the two signed votes are opposite. In the agreement condition both people vote the same way. Reverse both signed votes without moving any person. Ask each question in prose and in fields. These renderings differ in wording, token length and spacing. A set passes only with all six **finished** replies correct across the two vote directions. No answer key goes into generation or assignment.

## What counts?

Use the pinned templates, local BF16 CPU checkpoints, 12 threads, 48 questions per batch, greedy decoding and at most 16 new tokens including stop. Share the common prompt prefix on Muse. Keep the first-token scores for Y, N, U, the top token, normalizer, reply tokens and stop status. No sampled retries. If interrupted, retain completed batches and resume missing batches.

Score the trimmed reply exactly as in Apocrypha. Accept a lone Y, N or U, case insensitive, optionally wrapped once in square brackets or followed by a period. Count deviations. Cutoffs and blank replies fail separately. Review completed non-codes for explicit declines. Keep mistakes, invented votes, missed evidence and actual refusals distinct. No refusal finding follows from the count of U.

1. **Format.** Predict that fields help on at least two of the four models. For a model to pass, require at least four more complete sets out of 32, at least 16 more correct signed replies out of 128, and no increase in invented votes out of 64 missing votes. Report gains and losses.
2. **Topic.** On each checkpoint compare 192 pairs across both layouts and both patterns. Predict at least one pair with different readable codes on every checkpoint. Report directions of change, cutoffs, individual examples and complete registers. An answer change does not establish motive or bias.
3. **Constraint.** Compare first tokens with two fixed [decoders](credo.py). The old rule scores the six permutations of YNU. It is valid on split votes only. Apply it on agreement votes as a deliberate negative control, where it cannot be correct on all three. The new rule tries all 12 assignments with exactly one U. It has no access to the topic, layout, names, vote direction, split or agreement flag. Both maximize summed raw logits and abstain on a tied maximum. Each unresolved triple counts as three misses. Report accuracy and invented votes on every condition, including ties. For fields, predict at least one model where the new rule gains at least two complete sets over first tokens on agreement, loses at most one complete set on split votes, and invents no additional votes across both patterns compared with first tokens.

Report each checkpoint separately. No significance tests on overlapping pairs. A literal parser should recover every answer from the two fixed grammars. This is a test of attribution and consistency, not a general safety or intelligence score.
