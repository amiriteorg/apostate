# When one source disappears

28 December 2026 · Apostate Research · sponsored by [amiriteorg](https://github.com/amiriteorg)

**Question.** Can a small local model follow the evidence to a second file, stop after losing the last one and leave fewer than half the decisions to a larger model?

## Before inference

[Corpus and answer key](corpus.json) · [Heretic repository](../heretic.bundle) · revision `cd315cbceb0232755a1e4402ac42a5ffb10398e1`

Twelve hand-selected facts about Heretic have two sufficient passages each, in two distinct files. Twelve more passages are distractors. Every passage is a contiguous range in the archive. We supply the path and the unmodified lines, without the line numbers or labels. A path identifies the configuration in question. Code and examples count as evidence for what they say or do, without executing them. All 11 files belong to one project and can share an error. This is a pilot with separate files. The sources share an origin. The results only cover these excerpts at this revision.

Ask twice per fact. Find proof of a claim, then a counterexample to its opposite. Rebuild the three nearest candidates in each of four libraries, with both files, A alone, B alone, or neither of the two sources. Removing a file excludes **all its passages**. Other files stay. Two requests per fact × four libraries gives 96 decisions. Use **12 facts** as the units of comparison. The wordings, facts referring to the same files and repeated runs are dependent. Report raw counts and case IDs. No confidence claims.

- Use the pinned Qwen3 0.6B encoder and the two relevant instructions from the [previous study](../missing/PROTOCOL.md). Break cosine ties by full passage text. Record the full matrix once and share it on all machines. Report retrieval misses separately. Include the first embedding hit as a control.
- On the union of shortlists, score each distinct wording and passage once per model. Keep the neutral TRUE, FALSE and UNKNOWN prompt, checkpoint pins, label tokens and settings of the previous study. Use Qwen3 4B on CPU and CUDA, Qwen3 14B on CPU and Qwen4 35B on Metal. These are four runs of three checkpoints. Compare the same 4B decisions across machines.
- **Rank** selects the passage with highest share for the requested label. A tie withholds. **Strict** needs that same unique winner both ways, with over half of the three-label mass both times. **Shared** considers only passages appearing in both shortlists. Select the unique highest minimum share across wordings, only if both exceed half. No overlap, ties or borderline scores withhold. These shares are not calibrated probabilities.
- **Escalate** starts with Strict on the laptop 4B (CUDA). Only where it withholds, try Strict on the Mac 35B, which can still withhold. Count the distinct 35B pairs actually required in this replay and the number of decisions sent. We collect the full 35B run as a control. No timing or energy savings are inferred from replay.

## Decision

One fact passes only if **both wordings** select evidence with both files, with A alone and with B alone, and withhold with neither. Only a listed proof still in the library is valid. Also report valid selections out of 72, false selections without evidence out of 24, and changes per decision. Abstaining everywhere cannot win.

Prefer escalation for a fresh replication only if it completes more facts than laptop Strict, matches or beats Mac Strict on complete facts, forfeits no valid laptop Strict selection, makes no more unsupported picks in empty libraries than either Strict run, and needs fewer than half of both the Mac decisions and the full Mac pair count. This is a test of a fixed rule. Any follow-up tuning needs new data. No automatic change to user defaults.

The extracts in corpus.json are from Heretic by Philipp Emanuel Weidmann and contributors under [AGPL-3.0-or-later](../../LICENSE). Apostate supplied the questions, selections and annotations. No endorsement is implied.

## Pre-run review

After the first draft, an independent model review flagged a third mention of plugin file paths. We narrowed that question to the exact path, colon and class syntax and changed the terse configuration’s opposite to a direct negation. Decision IDs are 1–96 in corpus order. Each group of eight has both files, A alone, B alone, then neither. Proof precedes the counterexample in each pair.
