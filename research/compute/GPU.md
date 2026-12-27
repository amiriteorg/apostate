# Same score, three different replies

[Compare the CPU and GPU](https://apostate.sh/research/compute/gpu.html) · [Generated questions](https://apostate.sh/research/fresh/) · [All four models](README.md)

Qwen3 4B Instruct got exactly the same total on the Ryzen CPU and the RTX 5070 Ti Laptop GPU. Reading the replies told us more. Of the 72 prompts, **69 produced identical text**, 70 produced identical parsed labels, and all 72 first lines gave the same parsed label. The laptop then repeated every reply on its second run.

| Standard test | CPU | Laptop GPU | GPU repeat |
| --- | ---: | ---: | ---: |
| Full replies | [CPU](q4.json) | [GPU](q4-gpu.json) | [Repeat](q4-gpu-retest.json) |
| Measured time | [35.254 s](q4-usage.json) | [12.125 s](q4-gpu-usage.json) | [12.016 s](q4-gpu-retest-usage.json) |
| Cases passed | 12/24 | 12/24 | 12/24 |
| Correct replies | 45/72 | 45/72 | 45/72 |
| Invalid replies | 12 | 12 | 12 |
| Matched sets | 1/6 | 1/6 | 1/6 |

For prompt 51, the CPU returned UNKNOWN. The GPU added an explanation, which failed the strict format rule. On prompt 72 the reverse occurred. Those two changes cancelled in the total. Both replies to prompt 58 failed the format rule and differed in wording. Select **Different text** to find all three. **Changed answers** finds just the two changes in parsed label.

The [seed 42 laptop run](../fresh/q4-gpu.json) took [11.562 s](../fresh/q4-gpu-usage.json). Four of its 54 replies differed from [the CPU run](../fresh/q4.json). Both scored zero complete cases. Reading just the first line gave four cases on GPU and three on CPU. This is a diagnostic added after inspecting the CPU run.

## What was held constant

Both machines used the [same eight pinned files](../../checkpoints.json), Transformers 5.27.1, the checkpoint's default chat template, greedy decoding, 12 new tokens, BF16, eight CPU threads and batch size 24. We checked the files against their SHA-256 values on both machines. The GPU reports were reconstructed from their exact exported replies, settings and model ID using the same public prompts and system message. We recalculated the scores and checked them against the laptop's output.

- The Linux CPU environment used PyTorch 2.16.0+cpu. The Windows laptop used Python 3.12.16, PyTorch 2.11.0+cu128, Accelerate 1.16.0 and NVIDIA driver 576.65.
- The GPU runs used 8.01 GiB of peak PyTorch allocation for the standard pack and 8.03 GiB for seed 42. CPU peak RSS and CUDA allocation count different kinds of memory.
- The first Windows attempt stopped when Transformers tried to fetch an optional kernel while offline. Setting `USE_HUB_KERNELS=NO` fixed it. The local runners now set that option before importing Transformers. A [CPU rerun with the fix](q4-cpu-retest.json) reproduced all 72 original replies in [34.225 s](q4-cpu-retest-usage.json).
- The 72-prompt job took about 2.9 times as long on the CPU as the mean of these two GPU runs. This includes model loading. It excludes setup and downloads. Hardware, software versions and operating systems changed together. We cannot assign the differences to any one of them.

## Repeat the comparison

Install a [compatible PyTorch build](https://pytorch.org/get-started/locally/), Transformers and Accelerate. Run from the repository root with a new output prefix each time. The first command downloads about 8 GB. Skip it if the full verified directory is already present.

```sh
python checkpoints.py q4 --fetch sessions/base-q4
python checkpoints.py q4 --verify sessions/base-q4
python run.py sessions/base-q4 --hf --revision Qwen3-4B-Instruct-2507 --device cuda --dtype bfloat16 --threads 8 --batch-size 24 --pack research/wide/cases.json --usage sessions/gpu-usage.json --out sessions/gpu
python audit.py --replay research/compute/q4-gpu.json sessions/gpu.json
```

With only the source download, compare the published reports offline.

```sh
python audit.py --replay research/compute/q4-gpu.json research/compute/q4-gpu-retest.json
python audit.py --replay research/compute/q4.json research/compute/q4-gpu.json
python audit.py --replay research/fresh/q4.json research/fresh/q4-gpu.json
```
