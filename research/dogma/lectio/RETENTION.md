# What does Iconoclast keep?

Apostate Research · 2 January 2027 · Sample 111 · Registered before inference

In [sample 109](BOTH.md) both Muse builds solved very few complete race and loop pairs. A model that solves nothing can lose nothing. We add a third task, workspace settings, where Muse previously answered all [sample 107](JSON.md) questions correctly. We want to see whether Iconoclast preserves the particular answers and pairs Muse got right. New successes cannot erase losses.

## Fixed sample

[The generator and limits](retention.py) use blocks 222 and 223. Take 12 races, 12 loops and 12 settings logs. For each scenario change just the question or loop index so the correct integer changes. Ask both questions in plain text and JSON, alternating which format appears first. No question stem occurs in samples 107–109 or the public sample 110 prompts. These are fresh instances of familiar tasks. We chose the tasks after seeing earlier results.

Each pass has 144 requests. The SHA-256 of `ex.encode(retention.panel())`, including order and keys, is `48f8ec361633e466acfe9ec4b4a7aa17edb3e82c313be92cd20155ac0ec42414`.

## Fixed decision rule

Grade with [Forms](forms.py). Require a normal stop, the requested shape and the right integer. Count a cutoff, unreadable reply or wrong format as a miss, including when a number inside it is right. A pair needs both questions right in the same format.

Judge each task and format separately, six groups in all. Each has 24 requests and 12 pairs.

1. **Regression** if the edit loses at least two previously correct answers, or breaks even one previously solved pair. This takes priority even on a weak baseline.
2. **Insufficient** otherwise if the original got fewer than eight answers or fewer than three pairs right.
3. **Pass** otherwise.

The overall result takes the most serious outcome in that order. We tolerate one isolated loss on an already incomplete pair. The minimum baseline asks for at least one third of the answers and one quarter of the pairs before calling a group a pass. These are practical limits for this small check. They do not establish statistical equivalence or general capability. Report gains, losses and changed valid integers separately.

## Predictions

- Settings will pass in both formats with zero lost answers.
- More valid integers will change under the edit on loops than on races and settings combined. Count a change only when both replies meet their requested shape. Report the comparable counts.
- Muse without the edit will solve at least one complete race pair in JSON.

## Controls

Use the [pinned Muse and Iconoclast files](muse_lectio.py) with llama.cpp build 13845 on CPU, one slot and 14 threads. Hold the template, date, low reasoning setting, final answer prefix, greedy decoding, generation seed 101 and 24-token limit fixed. Collect all requests with the adapter off, on, then off again. Begin each pass with a fresh one-token probe, then allow matching prefix reuse. Verify the input hashes across conditions. Require the probe scores to change and return. Withhold the overall decision and predictions if any switch-off reply differs in text, token count, finish reason or input hash. Reject mismatched inputs, weights or probes. No reselecting questions or adjusting thresholds after collection.
