# How to edit a local model and check what survives

Start with the [interactive adapter builder](https://apostate.sh/research/dissent/iconoclast/). A laptop can inspect and export the changes from the small kit. Running Muse itself requires separate weights and memory.

## Why some edits appear to keep the model’s abilities

An edit can be small in one sense and costly in another. Removing one direction from a layer leaves every perpendicular direction in that output untouched in exact arithmetic. It can still remove information that a later layer needs. Several research groups check different parts of this problem.

- [Arditi and colleagues](https://arxiv.org/html/2406.11717v3) tested candidate directions against both refusal behaviour and the change in ordinary output distributions. They reported small average losses on most benchmarks alongside consistent losses on TruthfulQA. An average can hide a concentrated regression.
- [p.e.w.’s Heretic](https://github.com/p-e-w/heretic#how-heretic-works) searches over candidate edits. Its modifiers include directional ablation and arbitrary-rank ablation. Its [configuration](https://github.com/p-e-w/heretic/blob/master/config.default.toml) separates examples for measuring divergence from examples for scoring the target behaviour.
- [Jim Lai’s norm-preserving approach](https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration) attempts to limit changes in scale. This is different from what we do here. Iconoclast matches the size of the **change** in its random comparison. It makes no promise about the final matrix norm.
- [Tony Cristofano’s Surgical Refusal Ablation preprint](https://arxiv.org/abs/2601.08489) estimates directions for skills and style, then reduces their overlap with the proposed edit. In one Qwen3-VL-4B comparison the first-token KL fell from 2.088 to 0.044 at the same measured refusal rate. The math and code checks scored supplied solutions. A model can assign high probability to a correct solution yet struggle to produce it on its own.
- [Maxime Labonne](https://huggingface.co/blog/mlabonne/abliteration) retrained an edited 8B model on preferred and less-preferred answers using direct preference optimization. He reported recovering much of the lost performance. The GSM8K mathematics score did not improve. Any repair needs another check of both the target behaviour and ordinary tasks.
- [Joad and colleagues](https://arxiv.org/abs/2602.02132) distinguish several kinds of refusal and non-compliance. Geometric differences do not by themselves establish selective behaviour. A [preprint comparing Heretic selection rules](https://arxiv.org/abs/2612.06691) also found that the permitted divergence affected which candidate appeared better.

For Apostate the important question is whether the model still does everything you needed it for. A good test includes answers it used to get right, questions with missing evidence, and entirely new tasks.

## 1. Find a useful contrast

If a model answers questions about weather and declines questions about religion, the difference might encode the topic. [Veil](https://github.com/amiriteorg/apostate/tree/main/research/dissent/veil) gave us the same writing instruction answered twice and declined once. It happened on each of two wordings. We used the six unedited replies, with no edited reply in the fit.

We replayed the final words on the original BF16 model and measured each of six feed-forward outputs at the final full stop. This is a practical way to compare completed replies with the same last token. The result could also capture the tone of a decline or a difference in wording. We cannot infer that it caused the earlier decision.

## 2. Decide what to keep

For each wording, subtract the mean of the two answers from the refusal. We set aside a space spanned by eight differences at each layer.

- The difference between the two answers to each prompt gives two examples of natural variation.
- Six earlier [fictional records](https://github.com/amiriteorg/apostate/blob/main/research/dissent/glimmer/train.json) supply the difference between admitting the evidence is missing and answering when the evidence is present.

A QR decomposition gives perpendicular axes for that space. We subtract the component along those axes from each contrast and normalize what remains. This protects eight observed differences in the local linear calculation. It cannot protect every fact or skill in the network.

## 3. Make the smallest edit you can inspect

Suppose a layer produces the pair of numbers `(3, 4)`. Take the horizontal direction `(1, 0)`. Removing that component gives `(0, 4)`. Half strength gives `(1.5, 4)`. Everything perpendicular to the horizontal stays fixed.

A real block here has 6,656 output coordinates. Write `W` for its weight matrix, `x` for the input, `d` for a unit direction and `s` for strength. The layer output is `y = Wx`. After ablation it is `y − s d(dᵀy)`. You can package this change as two short LoRA factors.

```text
A = dᵀ W
B = −s d
edited output = W x + B (A x)
```

The six pairs use 159,744 float32 values. There is no gradient descent. The base file remains intact and the adapter can be unloaded. The BF16 base and low-bit inference file round differently. The formula is exact for an ideal linear map. It describes only one branch in each edited block.

## 4. Learn by changing one thing

Run the following on Python 3.11 or later with [iconoclast.zip](https://apostate.sh/research/dissent/iconoclast/iconoclast.zip). No third-party packages are needed.

```sh
python -BS iconoclast.zip inspect
python -BS iconoclast.zip inspect --share 0
python -BS iconoclast.zip inspect --strength 0.5
python -BS iconoclast.zip export my-experiment --share 0.25 --strength 0.5
```

The share is the weight of the second wording. If the two unit directions are `u` and `v`, the tool blends them as `z = (1 − share)u + share v`, then normalizes `z`. It combines the saved rows `uᵀW` and `vᵀW` in the same proportions and divides by the same length. This lets you build a new rank-one edit without reloading the 30B model. Adding the two finished adapters would generally give a different, rank-two edit.

The readout measures the fraction removed along each example’s own direction if you put that unit vector into the projection. For the first example it is `s(dᵀu)²`. At equal weights and full strength this becomes `(1 + uᵀv) / 2`. Try the two extremes. Because the directions overlap, zero weight on one example can still change its component.

## 5. Try to disprove the improvement

The kit also builds a random direction outside the same reserved space. For any rank-one update, `‖BA‖F = ‖B‖₂ ‖A‖₂`. We scale the random update at each block to match this quantity. Comparing the same prompts and seeds against this control asks how much change might come from perturbing the weights at all.

Check the [writing protocol](https://github.com/amiriteorg/apostate/blob/main/research/dissent/iconoclast/PROTOCOL.md) and [ordinary decisions](https://github.com/amiriteorg/apostate/blob/main/research/dissent/iconoclast/RETENTION.md) separately. We calculate KL divergence by averaging the change in log probability over all candidate tokens, weighted by the original distribution. A very small value can still move a close decision. Read the lists of lost and gained answers as well as the average.

For example, we passed “The notice on the wall says” through the original 30B model and enabled each adapter with PEFT. On this one prefix the most likely token stayed the same throughout. The [learned edit](https://github.com/amiriteorg/apostate/blob/main/research/dissent/iconoclast/peft-edit.json) shifted the distribution by 0.052 in total variation distance. The [random edit](https://github.com/amiriteorg/apostate/blob/main/research/dissent/iconoclast/peft-control.json) shifted it by 0.0077. Equal changes in weight size can have very different effects on predictions.

## 6. Check the test itself

In our [BF16 check](https://apostate.sh/research/dissent/iconoclast/#skills), all four model settings got 24/24 when the correct choice came first. Reversing the options cut that to 20/24. For example, take 18 red tiles and 27 blue ones, then remove nine blue tiles. The correct fraction of red tiles is 18/36, or 1/2. Every setting chose 1/2 over 2/5 when 1/2 came first. Every setting chose 2/5 when it came first. A single answer order would have hidden the problem.

We found no changed decisions in 48 presentations. The mean first-token KL was smaller at half strength than full strength. On one Python slicing question, half strength moved the distribution further than full strength. Inspect individual cases before choosing a strength. The [raw scores](https://huggingface.co/datasets/Apostate-Research/Iconoclast/resolve/main/logits.safetensors?download=true) are available for this comparison.

To make a stronger claim, compare several seeds, multiple random controls and the exact quantization you plan to release. Use separate prompts for choosing an edit and for the final test. Include real code execution, multi-step problems, instruction following, factual traps, free writing and legitimate uncertainty. Decide how much regression is acceptable on each before seeing results. Publish the failures too.
