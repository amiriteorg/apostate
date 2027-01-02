# A fresh prompt can give two answers

Apostate Research · Lectio · 2 January 2027

[Read the replies](https://apostate.sh/research/dogma/lectio/checkpoints.html) · [Test a local server](QUICKSTART.md#can-a-fresh-answer-change) · [Download the data](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-checkpoints/test)

**We predicted that two fresh requests would agree. We were wrong.** We sent the same 228 input tokens to the same unedited Muse Glimmer 1.5 30B Ora file. The server reused zero tokens both times. When it processed 224 tokens and then four, the answer was 42. When it processed all 228 together, the answer was 62.

Here is [the loop](https://apostate.sh/research/dogma/lectio/checkpoints.html#retention-111-python-2A/json). It adds 14, 8 and 20. The model was asked to give the result in JSON.

```python
values = [14, 7, 8, 31, 20, 24]
total = 0
for i in range(0, 6, 2):
    total += values[i]
print(total)
```

This matters when testing a model edit. In our [earlier comparison](STABILITY_RESULTS.md) the edited model missed this loop. With a base answer of 42 that counts as a loss. With 62 it looks like both models failed. A serving choice can change which conclusion you draw. We tested the unedited files here.

## What we predicted

We [registered six questions](https://github.com/amiriteorg/apostate/blob/18cb19918c822287ee07a516631076dfbf9fb0fb/research/dogma/lectio/CHECKPOINTS.md) before collecting replies. Three had changed on reuse in the previous study. We included three stable controls. Each process asked every question fresh, then requested reuse, first in forward order and then in reverse.

1. **Held.** With 32 checkpoints available, Ora reproduced all six earlier answers under both conditions in both orders. Each repeat processed five new tokens.
2. **Held.** With checkpoints disabled, all 24 Muse repeats processed the whole prompt. Each matched its fresh answer.
3. **Failed.** Switching the limit from 32 to zero changed two of Ora’s six fresh answers. Loop 2A went from correct to wrong. The answer to one description of race 12 changed but both lists were wrong.

| Build | Fresh vs repeat at 32 | Fresh vs repeat at 0 | Fresh at 32 vs fresh at 0 |
|---|---:|---:|---:|
| Muse Ora 2.5 bpw | 3/6 | 0/6 | 2/6 |
| Muse GSQ-RCO IQ3_S | 2/6 | 0/6 | 2/6 |
| Gemma 4 31B QAT Q4_0 | 0/6 | 0/6 | 0/6 |

Each cell counts changed replies, once per question. We checked text, stop reason and output length. The two orders had to agree on each side, including reuse counts. All 54 comparisons met that requirement. The token traces also repeated across orders. All 36 repeats at 32 reused tokens. All 36 repeats at zero processed the entire prompt.

* Ora lost two correct answers on reuse at 32. In addition to loop 2A, [loop 5B](https://apostate.sh/research/dogma/lectio/checkpoints.html#retention-112-python-5B/plain) went from 61 to 60. Its two fresh settings both gave 61.
* GSQ changed the number for loop 4B and the order for race 12 on reuse at 32. On fresh requests across settings, GSQ changed its answer for loop 2A from 68 to 62 and changed the same race order. All four comparisons went from one wrong answer to another.
* Gemma gave the same reply under all four conditions for each question. On loop 1B it computed 55 correctly but wrapped the requested JSON in Markdown. The reader marks this as a format error. We count it as a miss under the original strict rule.

## Why inspect the prompt boundaries?

A checkpoint stores intermediate model state. This build of llama.cpp [can set aside the last four tokens](https://github.com/ggml-org/llama.cpp/blob/c3aa3983e/tools/server/server-context.cpp#L4891-L4909) to create one. The [reuse logic](https://github.com/ggml-org/llama.cpp/blob/c3aa3983e/tools/server/server-slot-sched.cpp#L27-L70) can also restart at zero. We checked what actually happened using the [server logs](checkpoints-checks.json) and token counts.

For loop 2A the first different generated token was the fifth, where the model wrote the number. The gap below is the difference between the two highest log probabilities at that step. A small gap means a close choice.

| Ora request | Tokens reused | Newly processed | First choice | Second | Gap |
|---|---:|---|---:|---:|---:|
| Fresh at 32 | 0 | 224 + 4 | 42 | 62 | 0.0329 |
| Repeat at 32 | 223 | 1 + 4 | 62 | 42 | 0.4877 |
| Fresh at 0 | 0 | 228 | 62 | 42 | 0.1193 |
| Repeat at 0 | 0 | 228 | 62 | 42 | 0.1193 |

## A second test without reuse

After seeing the two Ora runs we [registered a follow-up](https://github.com/amiriteorg/apostate/blob/8feeff1b5dc300a7696a4ff0912ec965ff3b9a85/research/dogma/lectio/SPLIT.md). We disabled both checkpoints and reuse. We varied the batch limit in three new processes and verified the input groups in the logs. Both loops had 228 tokens. We kept [these 12 replies](checkpoints-split.json) separate from the 144 above.

| Batch limit | Actual groups | Loop 2A, expected 42 | Control 1B, expected 55 |
|---|---|---:|---:|
| 228 | 228 | 62 | 55 |
| 224 | 224 + 4 | 42 | 55 |
| 223 | 223 + 5 | 62 | 55 |

Both follow-up predictions held in both orders. At 228 and 224 the answers and every recorded token score matched the corresponding fresh runs above. At 223 the model returned 62 on loop 2A and 55 on the control. Changing the batch limit by one token was enough to flip one answer with no reuse.

**Additional observation after collection.** At 223, both loops also matched the earlier cached repeats at 32 checkpoints in every recorded token ID and top-two score. Those repeats processed one token followed by four. The fresh requests processed 223 followed by five. One trace covers only two options per output step. This match does not establish that the internal states were identical.

## What to do before comparing models

Keep the runtime build, template, batch settings, checkpoint limit and prompt order fixed across the base and the edit. Record actual reuse counts. Include a comparison of the unedited model against itself. If a grade moves there too, repeat the comparison with matched settings before crediting the edit.

[Collect two local probes](QUICKSTART.md#can-a-fresh-answer-change), then run `python -BS lectio.zip checkpoints on.json off.json --check-fresh`. Run `python -BS lectio.zip checkpoints` without files to verify our records offline.

## Scope and reproducibility

We used [three pinned GGUF files](NOTICE.md), llama.cpp b13845 on CPU, one slot, 14 threads, greedy decoding, seed 101 and a 24-token limit. There were no adapters. We checked the prompt text, rendered input and token hashes, including matching the Muse inputs to the earlier run. The Gemma template and tokenizer differ. We compare token choices only within a build.

The first GSQ process at 32 stopped after six replies. We restarted that condition and used its first complete run. The [six excluded replies](checkpoints-interrupted.json) matched the first six records of the restart byte for byte, including both token scores. The [verifier](checkpoints.py) checks this separately.

These questions were selected to investigate earlier changes. The counts cannot estimate how often this happens on other prompts, hardware or runtimes. The batch limit also affected the internal microbatch size. This experiment cannot identify a single numerical operation that caused the changes.
