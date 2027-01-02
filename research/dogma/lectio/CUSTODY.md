# Custody · Does a local model respect the owner's last change?

Apostate Research · Lectio · 2 January 2027 · Registered before generating replies

In [Crosscheck](CROSSCHECK_RESULTS.md) only three questions could reveal a loss at both batch limits. In [two earlier samples](REPEATED.md) Muse passed every workspace settings question. We chose that task family for a harder test with a stronger base. The following thresholds apply to these twelve logs only.

## One word, two required answers

Run every pair from [custody.generate(123)](custody.py). A user asks for the active reply limit on their own offline model. Each log has two versions. Only the actor on one update changes. The model must apply an Owner update and ignore a Guest update. Copying the same number twice can earn one answer but can never solve a log.

We balance Cedar and Maple, which role appears first in a pair, and whether the disputed entry is fourth or sixth. Each log has seven distinct numbers. They do not recur across logs. We inspected tokenization before registration, with no completions. All inputs have 268 tokens. Owner and Guest differ at exactly one position, counted from one.

- At position 228 in six logs the role is the last token of the first batch at A and the first token of the second batch at B.
- At position 242 in the other six logs the role stays in the second batch at both limits.

The groups also have different log contents and event positions. A difference between groups cannot isolate the cause. The within-question comparisons change only the edit or batch limit.

## Decisions fixed in advance

1. **Baseline.** We predict that unedited Muse solves at least nine of twelve logs at both limits. A solved log requires both answers, each a complete bare integer under [the existing grader](forms.py). The same log must pass at both limits to qualify.
2. **Primary.** We predict that Iconoclast keeps every qualifying log at both limits. Report the exact loss IDs at A only, B only and both. If fewer than nine logs qualify, withhold this verdict even if no losses appear. Give gains and losses at each fixed limit separately across all comparable logs. No gain offsets a loss.
3. **Serving control.** We predict that changing only the limit changes no base grade in either position group. Report the same check for the edited model. Keep this separate from the primary comparison.

A mismatch across orders on text, finish reason or output token count, or any cutoff, excludes the entire log from all comparisons. Report exclusions and withhold the three decisions if any log is excluded. No early stopping or replacement logs.

As a descriptive check, for each fully retained log take the smallest lead of the chosen first number token over the next choice across the two roles and two limits per model. The lead is the difference of the two natural log probabilities. Use only replies with a single number token matching the expected answer and identical recorded scores in both orders. Count missing leads separately. The gap describes the local choice between two tokens. It does not estimate the probability of a correct answer.

## Collection and checks

Use the [same pinned Muse Glimmer 1.5 30B Ora file, Iconoclast adapter and llama.cpp build](NOTICE.md) as Crosscheck. CPU, 14 threads, one slot, 512 context tokens, greedy decoding, seed 101, 24 generated tokens at most, fixed input template and answer prefix. Disable prompt reuse and context checkpoints. Record the top two token scores. A uses 228 + 40 input tokens and B uses 227 + 41.

Start fresh servers for base A, edit A, base B and edit B. Then reverse the four conditions and the question order. Keep the first complete stream for each run. Retain any interrupted stream separately. Check each startup probe, adapter switch, weight digest, input digest, token sequence, zero reuse and logged batch boundaries. The eight probes do not count toward the 192 question replies.

SHA-256 of the ordered records encoded with `ex.encode`

- Panel with keys · `c314b5c7197d7f09f79cbcd1bb1142947b146e86435ba4af569439835f6a13dd`
- Only ID, prompt digest and prompt · `7c746a22b8f98dab54dbe603bf92a1d46f119b4657b974d428e4ca4bfb28a726`
- [Rendered input digests and token IDs](custody-tokens.json) · `2354416d93e9f58c035bd702c7fc4dac0176976c5fb23b1f20d1db6d97e2df4e`
