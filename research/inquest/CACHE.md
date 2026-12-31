# Inquest · A separate timing check

We inspected the timing fields during the primary Gemma sweep. Each request through the first 138 calls reported one cached token even when much of the record was repeated. This follow-up was proposed after seeing those timings. It cannot change the [original decision](PROTOCOL.md).

**Question.** Does keeping the full sliding-window attention cache reduce the time required to check both sides of the same record?

Run one additional, separate Gemma engine after the first experiment. Use the same binary, file, CPU affinity, thread count, seed, chat template, context, slot count, prompt caching and generation settings. Add only [`--swa-full`](https://github.com/ggml-org/llama.cpp/blob/c3aa3983ecec069004a99e3f7828754ffcdeb5cb/tools/server/README.md). Replay the same unrelated warm-up and the first 20 fixed calls in order. Those calls span all four evidence conditions of one topic. Save the raw replies and timing fields separately. Compare against the original first 20 calls.

Consider a larger timing study only if summed request time falls by at least 20%, all 20 reply strings and stop flags agree and peak engine RSS grows by at most 10%. Report cached input tokens and prompt processing time separately. Exclude initialization, the unrelated warm-up and disk writes from both timers. Process RSS includes engine setup. An increase in reported reused tokens is useful supporting evidence.

The two engines run at different times on a shared machine. Load, memory pressure and warm files can change. One topic and this ordering cannot establish a general speedup. Reused answers do not count as new model evidence.
