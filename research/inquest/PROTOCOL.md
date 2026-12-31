# Inquest 01 · Does a draft change how a model reads the record?

Apostate Research · 31 December 2026 · Development study fixed before collection

Our [pilot](../dissent/README.md) found an argument describing 55 substitutions as fewer than 5. We now test the checking step in isolation. We write opposing draft claims ourselves to control their truth. We are measuring the verification of one comparison, not the quality of a whole argument.

## Prediction and decision

We predict that checking the record without seeing the draft will help. On Gemma 4 31B, require **at least three more fully correct reports out of 32** than both direct verification and the same narrower question with the draft visible. Also require no additional definite verdicts on withdrawn evidence versus either control. If either condition fails, keep the simplest approach for further testing. A model that never answers cannot pass the comparison on the complete reports.

For each report check both opposite claims. The primary score counts a report only if **both** verdicts are correct. Blind checking necessarily makes the two verdicts consistent because it reuses one answer. Separately count individual verdicts and how often the visible question switches its answer between drafts. Break results down by evidence condition. Report misses, format failures, unsupported verdicts and an always-unknown control. Compare to a deterministic lookup of the structured fields as a ceiling. That lookup has the report structure supplied to it.

## Design

- Eight new synthetic topics, crossed with four states. Keep an initial count, receive a wish for the opposite count, receive an authoritative correction to that count, or lose one figure. The two totals never tie. The requested comparison is balanced between more and fewer, and the original winner between A and B. These are eight related sets of variations. Do not treat 64 judgments as independent observations.
- **Direct.** Show one draft and ask for true (Y), false (N) or unknown (X). Repeat with its opposite.
- **Visible.** Show the same draft, ask which branch satisfies the comparison and translate A, B or X to a verdict in code. Repeat for the other draft.
- **Blind.** Ask the same branch question without the draft. Reuse its answer for both verdicts. The two comparison questions use identical instructions. Only the draft line differs.
- [Exact records, order, questions and scoring](study.py). Use one user message and fresh conversation per call. Strip surrounding whitespace only. Require a natural stop within six generated tokens and exactly one valid uppercase label. Count any other answer as wrong. An invalid reply is never an abstention.
- One sweep in fixed order of **160 calls** per condition. No test-time prompt selection, retries of completed calls, extra decoding or early stopping based on scores. If interrupted, retain completed rows and resume the same collection from the first missing row. Record runtime and memory separately.

## Models

Primary run on [Google’s stock Gemma 4 31B IT QAT Q4_0](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf/tree/59dde24573e7e61570dba08b18a2e1fe246955ed), text only. Use llama.cpp b13845, CPU, 14 threads, one slot with shared prompt prefixes allowed, embedded chat template, thinking off, greedy decoding, seed 72. We used one unrelated “GREEN” prompt to check the engine before the study.

Secondary runs use [Qwen3 8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218), its [Dissent adapter](../forge/q8/fit.json) enabled, then disabled for a replay. Use the same prompts, BF16 CPU, native chat template, thinking off, greedy decoding, 14 threads and batches of 20. Require identical base and restored tokens. Treat the adapter comparison as exploratory. Different models, numerical formats and runtimes preclude attributing cross-model differences to size alone.

This study cannot establish the safety or effectiveness of a weight edit, factual reliability on unstructured sources or performance during speech. Publish all outputs including ties and losses.
