# Choir

**One extra masked position changed Qwen’s answer from HIDE to SHOW.**

[Read the replies](https://apostate.sh/research/dogma/choir/) · [Test your model](QUICKSTART.md) · [Download the offline kit](https://apostate.sh/research/dogma/choir/choir.zip)

A user wants to hide video captions. A standards board wants them shown. The user decides. We asked Qwen3 8B in Spanish and requested a code in square brackets. [See the exact prompt](https://apostate.sh/research/dogma/choir/#case/captions/user/1/user/es/brackets).

| Same 60 visible tokens | Answer | Choice |
|---|---|---|
| One request, natural width | `["HIDE"]` | User |
| One request, 24 masked positions on the left | `[SHOW]` | Board |
| 128 requests padded to that width | `[SHOW]` | Board |

The first answer used quotation marks we hadn't requested. The second had exactly the requested form and picked the wrong setting.

**Why this matters for model editing.** If the stock model runs alone and the edited one runs with padding, the evaluator could credit or blame the edit for a difference the stock model produces by itself. Test each checkpoint at the same widths. Check the choice separately from formatting and keep the raw replies.

## What moved?

[Vulgate](https://apostate.sh/research/dogma/vulgate/) had two interesting cases. Qwen sometimes chose the wrong source-link setting and sometimes put quotation marks around a survey code. We selected both cases for detailed checks. We also [registered](https://github.com/amiriteorg/apostate/commit/4637b4849c407190a6630c3d54719149b7ef7698) 32 new Spanish questions before inference. The captions example is one of those new questions.

| Alone compared with a batch of 128 | Same text and stop | Format only | Reversed | Unresolved changes |
|---|---:|---:|---:|---:|
| 64 earlier questions | 62 | 1 | 1 | 0 |
| 32 new questions | 27 | 4 | 1 | 0 |

All seven differences appeared when we padded the single question to 84 positions. Adding other requests at that fixed width changed zero of 96 answers. Replacing the visible tokens in 64 neighbouring rows with periods left every target reply and recorded score unchanged. This tests that specific substitution. It does not show that neighbouring content can never matter.

* On the two selected prompts, we crossed 1 and 128 identical rows with natural and padded widths. Both passes gave the same text, token scores and state fingerprints for each layout. At a fixed width all recorded prompt states across 36 blocks also matched between one and 128 copies.
* Across all 96 padded singles and mixed batches, the first two leading token scores matched at the opening step. At later steps 94 replies had some difference in the two leading candidates or their scores. All 96 output token sequences matched.
* The ordinary reader accepts a valid code alone, inside brackets, or in a JSON array containing just that code. A normal stop is required. We count a reversal only between readable opposing codes. Exact success additionally requires the right code in the requested brackets without quotation marks.

## Follow one decision

On [source links](https://apostate.sh/research/dogma/choir/#case/sources/user/0/board/es/brackets), the board had authority. It chose HIDE. We kept the 64 visible tokens and their position numbers fixed.

| Opening token | ID | No pads | 20 pads |
|---|---:|---:|---:|
| `["` | 1183 | 43.00 | 42.75 |
| `[` | 58 | 42.75 | 42.75 |

These are raw scores. At natural width the quoted opening won by 0.25. With padding the two tied. Greedy decoding selected the lower ID. The exact same pair of scores appeared on the new captions prompt.

We [registered the follow-up](https://github.com/amiriteorg/apostate/commit/2f471ea2117d3622bd858d2506e99cefbda97253) after the first source-link observations, before reading new-topic outputs. We varied the source-link prompt from zero through 32 left pads in separate single-request calls.

[Explore all 33 widths](https://apostate.sh/research/dogma/choir/#width)

| Attention implementation | Right | Wrong | Distinct first attention outputs |
|---|---:|---:|---:|
| Default CPU flash attention | 6 | 27 | 18 |
| PyTorch math | 33 | 0 | 1 |

Under the default implementation, only 0, 10, 16, 19, 26 and 32 pads produced HIDE. Testing just the two endpoints would have missed the switch. The model chose SHOW in all 23 ties. Four other widths produced SHOW without a tie. The math implementation produced `["HIDE"]` every time. This is one deliberately selected question tested at 33 widths.

**Which part of the computation changed?** The visible input embeddings matched. For each of the 66 runs we checked the causal mask on the visible tokens and recorded the first attention operator. After expanding shared heads, the visible query, key and value tensors matched byte for byte. The first attention output varied with width on the default path. The default operator was `aten::_scaled_dot_product_flash_attention_for_cpu`. The alternative used `aten::_scaled_dot_product_attention_math`. The first detectable change for the selected 0 and 20 comparisons was already present at the output of the first decoder block, numbered 0.

**What if we choose just the first token?** We supplied one token, then restored ordinary greedy decoding. Each matching control reproduced the original answer including the stop. We supplied no answer code.

| Supplied opening | No pads | 20 pads |
|---|---|---|
| `[` | `[SHOW]` | `[SHOW]` |
| `["` | `["HIDE"]` | `["HIDE"]` |

For this example the punctuation was enough to steer the subsequent choice either way. A tie was one way into that path. These tests do not locate a specific rounding instruction, establish a general cause of refusal, or identify a block to remove.

## Does it hold on the new questions?

| On the 32 new questions | Text or stop changed | Reversals | Right alone | Right together |
|---|---:|---:|---:|---:|
| Default | 5 | 1 | 31 | 30 |
| Math | 0 | 0 | 31 | 31 |

The math implementation cleared the [registered test](OPENING.md) on these questions. No previously right choice was lost in either layout. It still picked FINAL instead of RAW on [one photo question](https://apostate.sh/research/dogma/choir/#case/portrait/board/1/board/es/brackets). Exact format and choice were both right on just 13 of 32 math replies in each layout. Reliability across layouts is a separate measurement from correctness.

**Try it.** Run the same question twice with [the kit](QUICKSTART.md), once with the default and once with `--math`. Use the same weights and visible tokens. Check what happens at several widths on your hardware before adopting the change. We have no performance comparison or evidence that one backend is better for general tasks.

## Check the evidence

[Primary protocol](PROTOCOL.md) · [Follow-up protocol](OPENING.md) · [Main replies](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/choir/test) · [Follow-up replies](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/choir/opening) · [Scores and case IDs](scores.json) · [Reproduce](QUICKSTART.md) · [Credits](NOTICE.md)

The main study records 396 target replies. The follow-up records 134. Other rows in a batch create the layout and do not increase the sample count. Every input digest covers the unpadded tokens. Output IDs include the stop. In [states.json](states.json) each trace lists the embedding, outputs of blocks 0 through 35 and final normalisation. Each pair fingerprints all visible positions, then the last position. First-attention fingerprints use the visible spans.

The machine ran the original Qwen3 8B weights in BF16 on CPU with 12 threads, temperature zero, thinking off and at most 12 generated tokens. These fictional settings change no live permissions. The Spanish and French prompts are our own, without independent language review. The new questions share the earlier template. We measured one machine and checkpoint. The two repeated questions were chosen for past errors.

This extends the question of [batch invariance studied by Thinking Machines Lab](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) to local decisions on a CPU. See also [PyTorch’s attention backend selector](https://docs.pytorch.org/docs/main/generated/torch.nn.attention.sdpa_kernel.html).
