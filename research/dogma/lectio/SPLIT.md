# Can a batch limit reproduce the change with caching off?

Apostate Research · Lectio · 2 January 2027 · Follow-up plan

We chose this question after seeing the first two Ora runs in the [checkpoint study](CHECKPOINTS.md). With 32 checkpoints, the server split loop 2A into 224 and four input tokens. It returned 42. With checkpoints disabled it processed all 228 tokens together and returned 62. Both requests forbade prompt reuse. These observations motivated this separate test.

Use the two JSON loops in the registered panel, 1B and 2A. Both are exactly 228 tokens. Keep the same pinned Ora build, server version, CPU settings, template, seed, output limit and two token scores. Use no adapter, set `--ctx-checkpoints 0` and send `cache_prompt=false` every time.

Start a new server for each `--batch-size` value, in order 228, 224, 223. Request 1B, 2A, 2A, 1B in each process. Keep all 12 replies separate from the main 144. Check the log for actual input groups of 228, 224 + 4 and 223 + 5 respectively. Reject the comparison for changed input, nonzero reuse, a different split or an incomplete process. Preserve an interrupted stream separately and use the first complete stream for each setting.

1. Predict that both answers at 228 will reproduce the fresh answers with checkpoints disabled. At 224 both will reproduce the fresh answers with checkpoints enabled. Require both repeats to agree in text, generated length and stop reason.
2. Predict that at 223 loop 2A will return 62 and control 1B will return 55, with the requested JSON and a normal stop on both attempts. This leaves five tokens together. The original cached repeat processed one followed by four.

Report the top two token scores at the answer and check whether entire traces match in the first comparison. These scores are descriptive. The batch limit can also change the internal microbatch size. This test can establish whether the limit alone suffices on these examples. It cannot isolate a single numerical operation.
