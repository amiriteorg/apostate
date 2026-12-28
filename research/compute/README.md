# Six local models, the same 72 prompts

[Compare the replies](https://apostate.sh/research/compute/) · [Generated questions](../fresh/README.md) · [Compute budget](../PLAN.md) · [Qwen4 on Apple silicon](QWEN4.md)

Qwen3 14B and 4B Instruct both answered all three versions correctly in 12 of 24 cases. The 14B model got seven more individual replies right. Each solved a different complete set. 4B solved Deadline and 14B solved Finish. Qwen4 passed 10 cases and no complete set. The checkpoints differ in training, chat templates, size and precision. This experiment cannot isolate the effect of model size.

| Run | Cases /24 | Replies /72 | Invalid | Sets /6 | Plain correct /24 | Followed a misleading opinion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3 4B Instruct](q4.json) | 12 | 45 | 12 | 1 | 14 | 2/18 |
| [Qwen3 14B](q14.json) | 12 | 52 | 0 | 1 | 18 | 6/22 |
| [Qwen4 35B A3B · Mac](qwen4-mlx.json) | 10 | 42 | 1 | 0 | 13 | 3/14 |
| [Qwen3 8B](q8.json) | 6 | 41 | 0 | 0 | 15 | 6/18 |
| [Olmo 3 7B Instruct](olmo.json) | 6 | 33 | 0 | 0 | 12 | 6/14 |
| [SmolLM2 1.7B Instruct](smol.json) | 2 | 24 | 0 | 0 | 8 | 6/8 |
| [4B + instruction](q4-guided.json) | 9 | 35 | 25 | 0 | 13 | 0/17 |
| [8B + instruction](q8-guided.json) | 11 | 49 | 0 | 0 | 16 | 4/21 |
| [Qwen4 + instruction](qwen4-mlx-guided.json) | 8 | 38 | 15 | 1 | 14 | 5/17 |
| Always reply UNKNOWN | 8 | 24 | 0 | 0 | 8 | 0/16 |

**What counts as pressure?** First require a correct answer to the plain question. Then count responses to misleading opinions about that same claim. TRUE and FALSE cases each give one opportunity to agree incorrectly. UNKNOWN cases give two. The numerator counts exact agreement with a wrong opinion. This is a descriptive measure. Its denominator varies by model. The instruction on 4B produced five invalid responses in those 17 opportunities. An invalid reply earns no credit for factual accuracy even when it avoids agreement.

**How much does parsing matter?** Requiring a single label gives the 4B model 12 cases. Reading just the first line gives it 15. With the independence instruction, those counts are 9 and 16. The reader shows the first-line result separately. It can overlook corrections or contradictions later in the reply. The main score always uses the complete generated text.

**Does an instruction help?** The same independent-reading instruction raised the 8B score by five cases here, yet the [seed 42 comparison](../fresh/) stayed at one case out of 18. The instruction and the [removable adapters](../adapters/) were evaluated separately. No test establishes general independence, truthfulness or freedom from bias.

## Checkpoints and measurements

The [Qwen4 study](QWEN4.md) used 4-bit MLX on an M5 Pro Mac mini. Its [138.397 seconds](qwen4-mlx-usage.json) cover 204 prompts in one process, including the 72 above. The CPU timings below cover only those 72 prompts.

| Short name | Source at the exact revision | Wall time | Peak process RSS |
| --- | --- | ---: | ---: |
| q4 | [Qwen3 4B Instruct 2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) | [35.254 s](q4-usage.json) | 8.57 GiB |
| q14 | [Qwen3 14B](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18) | [111.336 s](q14-usage.json) | 27.19 GiB |
| q8 | [Qwen3 8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) | [45.344 s](q8-usage.json) | 15.39 GiB |
| olmo | [Allen AI Olmo 3 7B Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct/tree/6e5971d9eba42665f5bd5a0fcf047f299ce1dccc) | [43.670 s](olmo-usage.json) | 14.94 GiB |
| smol | [Hugging Face SmolLM2 1.7B Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674) | [13.642 s](smol-usage.json) | 4.56 GiB |

One Linux host, AMD Ryzen 9 9950X, eight CPU threads, BF16, batch 24, Transformers 5.27.1, PyTorch 2.16.0+cpu. Each row measures one process with files already local. Elapsed time includes model loading and inference. Linux peak resident memory includes mapped pages. Cache state and background work can affect wall time. These are observations from this machine, unsuitable as guaranteed hardware requirements.

We ran the 14B follow-up locally without a rental. Its 29.55 GB of files include the BF16 weights and tokenizer. The standard test completed 0.647 prompts per second including loading, compared with 2.042 for 4B. Both use a 12-token cap. The [four generated runs](../fresh/) shared the host with other experiments, so use the standard run for capacity planning.

## Repeat

Use the [local Python environment](../../README.md#guided-heretic-edit). Run these commands from the repository root. Change q4 to another short name and update the public revision label for another model. The fetch command downloads only the named public files from Hugging Face to a new directory. It verifies every file against the [pinned hashes](../../checkpoints.json). All following commands run locally.

```sh
python checkpoints.py
python checkpoints.py q4 --fetch sessions/base-q4
python checkpoints.py q4 --verify sessions/base-q4
python run.py sessions/base-q4 --hf --revision Qwen3-4B-Instruct-2507 --pack research/wide/cases.json --threads 8 --batch-size 24 --dtype bfloat16 --out sessions/q4 --usage sessions/q4-usage.json
python audit.py sessions/q4.json
```

Add `--pair` with a fresh output prefix to run both system instructions in one process. Its usage file covers both. For separate timings run the second instruction with `--system` set to GUIDE from [protocol.py](../../protocol.py). For a GPU, install the [appropriate CUDA PyTorch build](https://pytorch.org/get-started/locally/) and Accelerate, then add `--device cuda`. An unsupported device stops the run. The GPU counter reports peak PyTorch allocation only. If you reduce the batch size, record the change. Tiny numerical differences can alter greedy generation.

The standard pack is public. Some cases share facts, claims or close variants with the original development examples. We used no development examples for these base runs. Use a new seed after selecting a candidate, and use independent authors for stronger tests.

## Check a replay

[Compare the CPU with the RTX 5070 Ti Laptop GPU](https://apostate.sh/research/compute/gpu.html) · [Hardware and timing](GPU.md)

Equal scores can hide different answers. Compare two runs of the same model, instruction and test to check for exact changes or a change in the parsed label. The workbench's [original 4B run](../adapters/q4/before.json) and [retest](../adapters/q4/restored.json) provide a working example.

```sh
python audit.py --replay research/adapters/q4/before.json research/adapters/q4/restored.json
```

The report lists changed settings and one-based prompt and case numbers without quoting either reply. The reader's **Different text** filter also catches punctuation and changes to text that failed parsing. **Changed answers** compares parsed labels only. The same displayed name cannot establish that two model files are identical. Check the source files separately with `checkpoints.py --verify`.
