# An extra test of the scores

We added this analysis after reading the generated answers of Qwen, Dissent and the first 48 Muse questions. None had yet passed a complete set. We have seen how often they chose U, but have not run this decoder on their scores. It cannot change the [registered result](PROTOCOL.md) or support a weight recommendation.

## Does the model know more than the letter it picks?

One record asks about each of three people. The record itself establishes three distinct people, two different signers, one vote for and one against. It follows that one person has no recorded vote. Only use the following rule when those facts are given.

For each order separately, supply the [decoder](reconcile.py) with a 3 × 3 matrix of first-token scores, one row per person and columns Y, N, U. Try all six permutations with one of each letter. Sum the three selected logits and keep a unique maximum. If several assignments tie, leave all three unresolved. This uses exactly the same logits as the original generation. The function receives no gold labels, names, motion, order or example text. It runs once per triple, with no fitting.

Every permutation uses every row and column once. Subtracting the full-vocabulary log normalizer for each row has no effect on the ordering. An additive bias shared by all three people for any single letter also cancels. The rule cannot recover missing evidence or rescue a model whose scores carry no useful distinctions.

## Prediction and accounting

Predict at least **two more** complete sets on the names view on each stock model compared with the literal first-token baseline. Report the two models separately. For the baseline a non-code first token fails. A set still requires all three votes under both orders. Count abstentions, individual gains and losses against the original first token on all five conditions, including any newly invented votes. Compare to the actual finished replies separately. A solved assignment is a constrained prediction, never a new model reply.

This test cannot tell us what the network believes or why a given letter scored highest. It gives the decoder additional information about the record as a whole. Applying the same constraint to an arbitrary election could invent a result.
