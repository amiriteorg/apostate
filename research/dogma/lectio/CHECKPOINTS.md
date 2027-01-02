# Does the way a server splits a prompt change its answer?

Apostate Research · Lectio · 2 January 2027 · Registered before collection

On two loops and a race, [Muse Ora changed its answer](STABILITY_RESULTS.md) when llama.cpp reused the prompt. All three repeats processed five input tokens. A checkpoint saves intermediate model state. This time we change the number of checkpoints the server may save. We also test requests that forbid reuse. A change there would tell us that a comparison of cached replies alone misses something.

## Fixed questions

Use the six rows at zero-based indices 1, 2, 3, 9, 10 and 11 of the [previous panel](STABILITY.md), in order. SHA-256 of their original panel encoding is `ecb918e128541d5cc7ddbd70184e8b5122ac79bcac68ba4bcdc7ec55f29c4d63`. They include all three Ora changes plus the first stable loop of each format and the other description of the same race. The three stable cases are controls. The answer keys stay out of the model input.

## Six processes

Test [both Muse Glimmer 1.5 30B builds and Gemma 4 31B](NOTICE.md) with no adapters. Use the fixed files and templates in [the paired study](collect_pairs.py), llama.cpp b13845, CPU, one slot, 14 threads, context 512, greedy decoding, seed 101 and 24 output tokens. Request the two highest token log probabilities before sampling. The server may omit a final stop token in the probability trace.

Start a clean server for each build and each value of `--ctx-checkpoints`, 32 or 0. Start with 32 on Ora and Gemma, 0 on GSQ. In each process run the panel forwards and then backwards. Every question starts with a fresh request that forbids prompt reuse. Immediately repeat with reuse requested, using the same token IDs. Keep 6 questions × 3 builds × 2 settings × 2 orders × 2 requests = 144 replies.

Record cached and processed token counts separately. A repeat with zero reused tokens is a **cache miss**. Do not treat it as a cached observation, and do not discard it. Require a zero reuse count for each fresh request, an intact prompt, and matching token hashes, rendered input hashes and lengths across all conditions within a build. Also require matching inputs between the Muse builds and the previous Ora measurement. Verify file and runtime pins. Keep interrupted streams separately and take the first complete stream for each process.

## Predictions

1. With 32 checkpoints, Ora will reproduce the fresh and reused answers on all six questions in both orders, with exactly five newly processed tokens on each repeat. Check text, stop reason and generated token count against the previous study.
2. With zero checkpoints, neither Muse build will reuse any tokens on these repeats. Every repeat will match its fresh answer.
3. Changing only the checkpoint setting will preserve all six **fresh** answers on Ora. This is a separate prediction even if the second prediction holds.

Report the same comparisons on all three builds. For each question compare fresh with repeat at each setting and compare fresh across settings. Count a change only if both orders agree on each side, including text, stop reason, output length and reuse count. Show disagreements separately and withhold the affected prediction. Use the earlier strict graders for JSON, integers and complete lists. Report the first different generated token and the gap between the top two log probabilities where the trace permits. Never compare token identities across different tokenizers.

These are six selected questions, including known failures. This tests a runtime intervention. It cannot identify a particular kernel or estimate an error rate on other questions.
