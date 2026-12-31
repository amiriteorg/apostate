# Before editing a frontier model

**Next target for a text edit is [Qwen3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0).** We can read the original BF16 tensors directly, and the text layers have dense feed-forward blocks. The actual edit still needs testing. None of the five models below is enabled for editing.

Run `python -S frontier.py` for the saved inventory. With the pinned packages installed, run `python frontier.py --rehearse` offline. It constructs empty Transformers models on PyTorch’s meta device, checks names and shapes against the real Qwen shard headers, then checks the dimensions of the proposed factors. The two configurations in `configs/` are verbatim from Qwen under Apache 2.0. No weights are loaded during rehearsal.

| Pinned release | Original shards, decimal GB | Checked so far | Next constraint |
| --- | ---:| --- | --- |
| [Qwen3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 55.56 | All 128 proposed tensors | Two attention types and a separate visual tower |
| [Qwen4 35B A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 113.65 | All 120 proposed tensors | Packed experts and residual streams |
| [gpt-oss 20B](https://huggingface.co/openai/gpt-oss-20b) | 13.76 | Config and index | MXFP4 expert layout |
| [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | 510.30 | Config and index | FP8 and 384 routed experts |
| [GLM 5.4](https://huggingface.co/zai-org/GLM-5.4) | 780.24 | Config and index | MXFP8, 256 experts and a separate license review |

These are download sizes for the indexed weights. Peak memory depends on implementation, sequence length, KV cache, activations and scratch space. We used existing hardware. A second BF16 copy of 27B would take about 56 GB of additional disk. Keep the edit as a vector through evaluation. A single shared 5,120-element float32 direction takes 20,480 bytes before metadata.

## What the headers tell us

* Qwen3.8 has 48 linear-attention output matrices and 16 full-attention outputs with shape [5120, 6144]. The 64 MLP down projections are [5120, 17408]. Transformers 5.27.1 instantiated Qwen3_5ForConditionalGeneration on the meta device and matched all 128.
* [Qwen4](https://huggingface.co/blog/qwen4) has 30 linear and 10 full-attention outputs [2048, 4096], 40 shared-expert outputs [2048, 512] and 40 packed expert banks [256, 2048, 512]. Transformers instantiated Qwen4MoeForConditionalGeneration and matched all 120. A shared direction would act on the 2,048 output channels of each expert. The block also uses attention and MLP hyper-connections. Measure the state before and after each residual update before assuming one direction can be shared.
* The 4-bit MLX version on the Mac was a separate **unedited** inference check. Its tensors use a different format. The 48-prompt comparison says nothing about the success of an edit to the original BF16 weights.

## First live run

1. Load a pinned 27B text session with a batch of one. Record actual memory, tokens and chat template. Keep the vision components intact. Capture only the final prompt position at the requested layers.
2. Fit on matched pairs and select on development data. Verify each residual write against the direct projection for both attention types. Require zero strength and disabled controls to reproduce original tokens. Compare the edit with an instruction and a same-strength random vector.
3. Freeze a new evaluation set and decision rule before selecting a candidate. Include field extraction, absent fields, multilingual factual recall, ordinary reasoning and tasks unrelated to the fit. Save every regression. Recheck a sample on a second machine with the same model, precision and template.
4. Only then try a separate copy. Reopen it from disk and compare answers to the removable adapter. Publish discrepancies and tensor hashes. Review the upstream redistribution terms for each model and format.

To refresh the inventory, run `python frontier.py --refresh new-report.json` with internet access. This reads public metadata for the exact revisions in [frontier-pins.json](frontier-pins.json), checks the shard lists and requests a bounded prefix from each original Qwen shard. The saved [report](frontier.json) lists tensor names, shapes, counts, config hashes and index hashes. Identifying a matrix does not establish that it encodes a refusal.
