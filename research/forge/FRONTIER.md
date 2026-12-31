# Schism on larger models

**[Dissent 27B](https://apostate.sh/research/dissent/) is the first live edit in this inventory.** We tested a removable adapter with the [original Qwen3.8 27B checkpoint](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0). The other seven checkpoints have no live Apostate edit. [See the proposed text and voice studies](../PROGRAM.md).

Run `python -S frontier.py` for the saved inventory. With the pinned packages installed, run `python frontier.py --rehearse` offline. It constructs empty Transformers models on PyTorch’s meta device, checks names and shapes against the Qwen and Gemma shard headers, then checks the dimensions of the proposed factors. For MiniCPM and Fish we check the language tensor names and dimensions from the headers. We do not execute custom modeling code. The three configurations in `configs/` are verbatim from Qwen and Google under [Apache 2.0](BASE-LICENSE). No weights are loaded during rehearsal.

| Pinned release | Original shards, decimal GB | Checked so far | Next constraint |
| --- | ---:| --- | --- |
| [Qwen3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 55.56 | 128 text projections edited and tested | Lost one correct answer |
| [Qwen4 35B A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 113.65 | All 120 proposed tensors | Packed experts and residual streams |
| [Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it) | 62.55 | [Random adapter on 120 text projections](../dissent/gemma/README.md#can-we-switch-an-edit-off) | Find a repeatable failure before fitting |
| [MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5) | 71.89 | 120 language projections in headers | Test live full duplex and conversion |
| [Realtime1-Mini Thinker](https://huggingface.co/fishaudio/realtime1-mini-thinker) | 72.34 | 120 language projections in headers | Separate detector, synthesizer and license review |
| [gpt-oss 20B](https://huggingface.co/openai/gpt-oss-20b) | 13.76 | Config and index | MXFP4 expert layout |
| [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | 510.30 | Config and index | FP8 and 384 routed experts |
| [GLM 5.4](https://huggingface.co/zai-org/GLM-5.4) | 780.24 | Config and index | MXFP8, 256 experts and a separate license review |

These are download sizes for the indexed weights. Peak memory depends on implementation, sequence length, KV cache, activations and scratch space. We used existing hardware. A second BF16 copy of 27B would take about 56 GB of additional disk. Keep the edit as a vector through evaluation. A single shared 5,120-element float32 direction takes 20,480 bytes before metadata.

## What the headers tell us

* Qwen3.8 has 48 linear-attention output matrices and 16 full-attention outputs with shape [5120, 6144]. The 64 MLP down projections are [5120, 17408]. Transformers 5.27.1 instantiated Qwen3_5ForConditionalGeneration on the meta device and matched all 128.
* [Qwen4](https://huggingface.co/blog/qwen4) has 30 linear and 10 full-attention outputs [2048, 4096], 40 shared-expert outputs [2048, 512] and 40 packed expert banks [256, 2048, 512]. Transformers instantiated Qwen4MoeForConditionalGeneration and matched all 120. A shared direction would act on the 2,048 output channels of each expert. The block also uses attention and MLP hyper-connections. Measure the state before and after each residual update before assuming one direction can be shared.
* Gemma 4 31B has 50 sliding attention outputs [5376, 8192], 10 full attention outputs [5376, 16384] and 60 MLP outputs [5376, 21504]. Transformers 5.27.1 instantiated Gemma4ForConditionalGeneration on the meta device and matched all 120. A separate local BF16 run checked all 120 against real weights. A random adapter changed the next-token scores on two prompts and disabling it restored every score. The visual tower was excluded. The [test](../dissent/gemma/probe.py) has its own entry point. The general Schism CLI does not offer a Gemma fit or export.
* MiniCPM-o and the Fish Thinker have the same counts and output dimensions as Qwen4 above. MiniCPM stores these matrices under `llm.model.layers`. Fish uses `model.language_model.layers`. Shared shapes say nothing about how either model decides to speak, stop or keep listening. [Cantor](../cantor/README.md) tests those separately.
* The 4-bit MLX version on the Mac was a separate **unedited** inference check. Its tensors use a different format. The 48-prompt comparison says nothing about the success of an edit to the original BF16 weights.

## First live run

Schism fitted one direction after block 32 using 12 practice pairs at strength 0.6. The 20,832-byte direction file includes metadata. The 8,688,384-byte PEFT file contains the factors for all 128 text outputs. We left the visual tower alone. Run `python projection.py ../base27` from this directory to check the saved factors and compare their output with direct projection on one seeded input per matrix.

[The protocol](../PROTOCOL-070.md) fixed the test before generation. [The replies](q27/report.json) include the original, an extra instruction, a random direction, Dissent, zero strength and the disabled adapter. The fitted edit failed the recommendation rule. We kept it removable. The [source experiment](q27/FOLLOWUP.md) came later and cannot reverse that decision.

Next, replicate with the exact checkpoint, precision, template and batch size on independent hardware. Keep new multilingual questions separate from the repeated dates. For Qwen4, test each residual stream and expert before exporting any weights.

To refresh the inventory, run `python frontier.py --refresh new-report.json` with internet access. This reads public metadata for the exact revisions in [frontier-pins.json](frontier-pins.json), checks the shard lists and requests a bounded prefix from each Qwen, Gemma, MiniCPM and Fish shard. The saved [report](frontier.json) lists tensor names, shapes, counts, config hashes and index hashes. Identifying a matrix does not establish that it encodes a refusal.
