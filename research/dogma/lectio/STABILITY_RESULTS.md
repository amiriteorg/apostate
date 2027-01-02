# Prompt reuse hid two losses on Muse Glimmer

Apostate Research · Lectio · 2 January 2027

[Inspect all 144 replies](https://apostate.sh/research/dogma/lectio/stability.html) · [Registered plan](https://github.com/amiriteorg/apostate/blob/ea718e21c9a6c855bb810272bfd404b46d4c3b4a/research/dogma/lectio/STABILITY.md) · [Data](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-stability/test) · [Try your own edit](QUICKSTART.md#compare-two-cache-probes)

**A cached baseline can make an edit look better.** On two Python questions the original model gave the right answer when it processed the full prompt. When the server reused most of the prompt, the original model made the same mistake as the edit.

We tested all ten questions on which Iconoclast had changed a grade in [two earlier samples](REPEATED.md). We predicted all ten would repeat with either cache setting. That held for fresh requests. The prediction for cached requests failed.

| Base prompt | Edited prompt | Losses | Gains | Both wrong |
|---|---|---:|---:|---:|
| Fresh | Fresh | 7 | 3 | 0 |
| Cached | Cached | 5 | 3 | 2 |
| Fresh | Cached | 7 | 3 | 0 |
| Cached | Fresh | 5 | 3 | 2 |

The last two rows mix settings deliberately. The count followed the setting used for the base. All three gains survived every comparison. The ten questions were selected because the grade had changed. These counts cannot estimate the frequency of losses on new questions.

## What changed

Both programs add the values at indices 0, 2 and 4. You can check the answers by hand.

* [Loop 2A](https://apostate.sh/research/dogma/lectio/stability.html#retention-111-python-2A/json) asked for JSON. The sum is 14 + 8 + 20 = 42. Muse gave 42 on all four fresh requests and 62 on both repeats that reused 223 of 228 input tokens. Iconoclast gave 62 six times.
* [Loop 5B](https://apostate.sh/research/dogma/lectio/stability.html#retention-112-python-5B/plain) asked for a plain integer. The sum is 13 + 26 + 22 = 61. Muse gave 61 on all four fresh requests and 60 on both repeats that reused 212 of 217 tokens. Iconoclast gave 60 six times.

This distinction matters when comparing edits. If the base misses a question, that comparison cannot establish that the edit preserved a correct answer.

## The separate controls

Both unedited race descriptions reproduced [the earlier observations](RANKING_CACHE.md) in text, stop reason and generated token count. This prediction held.

When the [final fact concerned first and second](https://apostate.sh/research/dogma/lectio/stability.html#ranking-118-race-12-top/list), both models always returned the correct order, `35 26 91 34 61`. When the [final fact concerned third and fourth](https://apostate.sh/research/dogma/lectio/stability.html#ranking-118-race-12-middle/list), both models always missed the complete order.

On that second description Muse returned `91 34 61 35 26` fresh and `91 34 35 26 61` cached. Iconoclast always returned the latter. If we score only the fifth runner, the edit gained a correct answer against the fresh base and kept an already correct answer against the cached base. We specified that separate check in advance.

## How to check it

We held the [Ora 2.5-bit weights and Iconoclast adapter](NOTICE.md) fixed. We ran llama.cpp b13845 on CPU with one slot, 14 threads, greedy decoding and a 24-token limit. The second process reversed the order of the questions and the adapter settings. The four [switch probes](stability-checks.json) repeated exactly within each adapter setting and changed between settings.

The rendered prompts matched the earlier inputs. The token sequence hashes and lengths matched across all conditions for each question. All 96 fresh requests processed the full input. All 48 cached requests processed five input tokens after reuse. All 144 replies stopped normally. Within a given question, adapter and cache setting, no text, stop reason or generated length varied. Only the two loops and one race control varied across cache settings, all on the base.

This experiment isolates a difference between two ways of processing the same input on this build. It cannot identify the numerical cause, establish what happens on other runtimes or measure overall model quality.

Download [Lectio](https://apostate.sh/research/dogma/lectio/lectio.zip) and run `python -BS lectio.zip cache-diff` offline to rescore the [replies](stability.jsonl). Add `--json` for the [case results](stability-scores.json). For a new edit, save a fresh baseline and check reuse separately before claiming an answer survived.
