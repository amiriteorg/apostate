# Can one finish order replace three separate answers?

Apostate Research · Lectio sample 118 · 2 January 2027 · Registered before inference

In [sample 116](WORDING_RESULTS.md), two unedited Muse builds often returned the winner when asked for second or fourth. A complete order forces a model that follows the format to use each bib once. That might stop repeated answers without teaching it how to order the runners. We will check the actual places, the complete order and what the switch loses.

## Change one response strategy

Use 12 new races from `wording.panel(118)`. In each, present the winner’s comparison last in one description and the third-place runner’s comparison last in the other. Six races use “beat” at the end and six use “lost to”. Keep the four facts identical within a description. Alternate which ending comes first across races.

For each of 24 descriptions, send four independent requests with no chat history. Ask separately for first, second and fourth, then compare these answers with the corresponding positions in one list. The requests run in a balanced order. Every request type occupies each position three times per ending and follows every other type three times per ending. First place is a control for a skill the change could break.

> Give the five bibs in finish order, from first to last.
> Reply with only the five integers separated by spaces.

The SHA-256 of `ex.encode(ranking.panel())` is `0b554e320bdb95d6f6bfe107d2c4963018ec6d97fe763a1f2c9a73a0dba1b013`. It fixes the 96 requests, answer keys and order. The collector sends prompts only. It never gives the model the finish order or any earlier answers.

## Decisions fixed in advance

Score Ora 2.5bpw v2 and GSQ-RCO IQ3_S separately. Treat each race as one unit with two related descriptions. Use the existing plain integer grader for direct answers. Accept a list only after a normal stop with exactly the five original bibs once each, separated by whitespace. Split on whitespace, keep the order and compare strings. Never sort or repair. An invalid list misses all three places. Count invalid responses separately.

1. **Recovery.** The list must gain at least 12 net correct answers on the 48 second- and fourth-place questions. It must also improve the number right in at least 8 of 12 races, counting the four target answers per race. A tie is no improvement.
2. **Preservation.** The list must keep every correct direct answer across the 72 place comparisons, including first place. Require at least 12 correct direct first-place answers so the control is informative. Otherwise mark preservation untested.
3. **Complete orders.** Predict at least 12 exact five-runner lists out of 24. A list can get the three tested places right while swapping third and fifth.

Recommend the switch on this sample only if all three checks pass on both builds. A failed check stays in the report. Show each gained and lost answer, changes by ending, races improved, tied and worse, invalid counts, and the number of decoded tokens for the 72 direct requests versus the 24 lists. Token totals measure generation work, not latency. The thresholds are descriptive. A gain here cannot establish retention on unrelated tasks.

## Controls

Use the [same two pinned files, template and settings as sample 116](WORDING.md). Use one slot, greedy decoding, 24 output tokens per request and no weight edits. After each build, replay races 1 and 12 in reverse request order. Keep the 16 replays per build separate. Reject any changed keys, request order, weight, runtime or replay input. Require identical rendered inputs, token sequences and input lengths between the two builds. Withhold all decisions on any cross-build input mismatch or replay mismatch.
