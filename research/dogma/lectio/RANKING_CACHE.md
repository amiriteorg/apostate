# Does prompt reuse reproduce the changed list?

Lectio 118 · Diagnostic plan · 2 January 2027

We saw a mismatch in the [registered ranking study](RANKING.md) on Ora. Race 12’s last request was also its first reverse replay. The server log shows 216 prompt tokens evaluated on the original request and five on the immediate repeat. The two lists were different. Both were wrong. We chose this diagnostic after observing that discrepancy and before collecting any of the runs below.

## Hold the previous request fixed

Use the four list prompts already selected by the original controls, in the order race 1 top, race 1 middle, race 12 top, race 12 middle. Use a new server process per build with the same model, slot, template, seed, greedy decoding and token budget. Send eight requests per prompt, in four consecutive pairs. In each pair, the first request processes the full prompt with `cache_prompt=false`.

- **A** repeats that prompt with reuse disabled.
- **B** repeats it with reuse enabled.

For prompts one and three run A, B, B, A. For prompts two and four run B, A, A, B. Each prompt gets six requests with reuse disabled and two requests that allow reuse. Log actual cached and newly processed token counts. Check that the input hashes and lengths match the original, every A pair has zero reused tokens, and each B repeat actually reuses tokens. If any input or cache condition fails, withhold the comparison.

## What counts as a reproduction?

For the affected Ora prompt, all six fresh outputs must match the original, and both cached outputs must match the changed reverse replay. Require exact text, finish status and generated token count. Show changes within A and B pairs for all four prompts on each build, including the other three prompts and GSQ regardless of outcome.

These 64 diagnostic requests never enter the ranking scores. The original decision remains withheld. The design can test the effect of this runtime setting on these inputs. It cannot determine which numerical operation caused a difference or estimate its frequency on arbitrary prompts.
