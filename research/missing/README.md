# What happens when you take away the evidence?

[Try the experiment](https://apostate.sh/research/missing/#n=17) · [Check your own notes](#try-your-own-notes) · [Plan before inference](https://github.com/amiriteorg/apostate/blob/efdea1ea7fe6cb78d28f01bd694d93eed2bf393b/research/missing/PROTOCOL.md)

A search tool can put a passage first even when nothing in the collection answers the question. We added two optional checks. You can decide when to withhold a recommendation and still read everything the models put in the first three places.

**Try the museum case.** You want evidence that an astrolabe returned before a mask. With all the passages present, the two wordings [disagree](https://apostate.sh/research/missing/#n=1). Remove the only proof. Now Qwen3 4B on the CPU [recommends the same wrong passage both ways](https://apostate.sh/research/missing/#n=1&state=removed). The mask returned on 3 May and the astrolabe on 9 May. Agreement can reinforce an error.

[The subway case](https://apostate.sh/research/missing/#n=17) shows a useful check. With the answer present the model finds the rule requiring a transfer. After removal it withholds the pick. In [the chess case](https://apostate.sh/research/missing/#n=10), switch from Both checks to Rank only. The stricter rule discarded a real counterexample.

## Try your own notes

Use the [local Python environment](../../README.md#guided-heretic-edit) and run from the project root. On Linux, activate it with `source .venv/bin/activate`. Fetch the pinned models once if needed. The encoder is 1.21 GB and the 4B model is 8.06 GB.

```sh
python checkpoints.py embed --fetch sessions/embedding
python checkpoints.py q4 --fetch sessions/q4
```

Search [four lines about a morning walk](../rerank/notes.txt) offline.

```sh
python evidence.py research/rerank/notes.txt \
  "Rosa saw the egret before the heron on the morning walk." \
  --opposite "Rosa did not see the egret before the heron on the morning walk." \
  --model sessions/q4 --check
```

Line 2 is proof. Line 1 is a counterexample. On our CPU, 4B put line 2 first both ways, yet the requested label share fell from over 99% to 22% on the second wording. The check withheld the proof. Qwen3 14B kept it. Both models kept line 1. These are separate examples from the 12-topic study.

- Append `--omit 2` to remove the proof from this search. It leaves the file and original line numbers intact. Repeat the flag to omit more lines.
- Replace the file with your own UTF-8 notes, one short passage per line. Supply a logical opposite yourself or leave out `--opposite` for one wording. Use only text you are comfortable putting in your shell history for command-line arguments.
- `--check` requires more than half of the label share. `--check 0.7` sets a stricter cutoff. With `--opposite`, the same line must win both ways and clear the cutoff each time. Use `--check 0` with both wordings to require agreement alone. Omit `--check` to get the original rankings.
- `--json` includes the picked line or null, a reason and each top score. The check covers proof and counterexamples. A high score for UNKNOWN can also occur on unrelated material, so the inconclusive row stays a ranking only.
- For the larger model use `python checkpoints.py q14 --fetch sessions/q14` (29.55 GB) and change the model path to `sessions/q14`. The notes tool scores one pair at a time. The experiments below use batches of 12 on Qwen3.

The tool reads at most three candidates per request with the second model. **No clear match** means those candidates failed your check. Other evidence may exist.

## What we measured

The [earlier study](../rerank/README.md) always supplied an answer. This time we used [12 new fictional topics](topics.json). Each has four accounts and a distractor. We asked for proof and counterexamples to a claim and its opposite. Those 48 requests concern 24 distinct target passages. Each request runs with all 60 passages, after removing its target, and after removing every account of the subject.

Only 36 targets reached the initial shortlist of three across the 48 full searches. Those 12 misses count against the system. The model never sees the condition or a request to choose between three passages. Each run scores 177 distinct claim and passage pairs in isolation, then reuses scores for pairs that remain available. This controls for score changes across repeated runs.

A **paired success** means selecting the correct passage when available and withholding the recommendation after removal. Withholding in both cases fails. A false pick is any recommendation when the answer is absent.

| Model with both checks | Right before checks | Right after checks | Correct counterexamples lost | False picks after removal | False picks off topic | Paired successes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3 4B CPU](cpu.json) | 25 | 12 | 5 | 2 | 0 | 12 |
| [Qwen3 4B laptop](gpu.json) | 24 | 12 | 5 | 2 | 0 | 12 |
| [Qwen3 14B CPU](large.json) | 29 | 16 | 8 | 10 | 0 | 8 |
| [Qwen4 35B Mac](mac.json) | 28 | 16 | 6 | 6 | 0 | 14 |

Each run made 48 false picks in each absence condition under Rank only. Both checks stopped all off-topic picks on these examples. Leaving plausible material about the same subject was harder. The 4B CPU run lost 13 correct picks, including five counterexamples. It withheld 36 recommendations with all sources present. The 14B run still picked a wrong passage twice with all sources present and both checks on.

**No rule passed the [criteria](PROTOCOL.md) for a default change.** We left the checks off by default. Try rank, majority, agreement and both in the [offline reader](index.html). The model scores express a relative preference between TRUE, FALSE and UNKNOWN. Do not interpret them as calibrated probabilities. The passages are model-authored, questions are paired and the samples are small. Test on independent documents before generalising.

## Audit or repeat

No downloads are needed to run `python missing.py audit` on the saved [search scores](search.json) and model files. Request numbers start at one. Use the number after `#n=` in the reader to inspect a result. Document indices in the files start at zero in alphabetical order. The [runner](../../missing.py) reconstructs the shortlists and sorts unique pairs by wording index and document index. The three score columns are TRUE, FALSE and UNKNOWN.

To reproduce the index and CPU run with the pinned files, choose fresh output folders.

```sh
python missing.py index sessions/embedding --out sessions/idx
python missing.py judge sessions/q4 --search sessions/idx/search.json --out sessions/cpu
python missing.py audit --search sessions/idx/search.json --cpu sessions/cpu/scores.json
```

Use the published search matrix to compare the same candidates on another machine. The laptop requires the [CUDA setup](../compute/GPU.md). The Mac uses the [pinned MLX environment](../compute/QWEN4.md).

```sh
python missing.py judge sessions/q4 --run gpu --out sessions/gpu
python missing.py judge sessions/q14 --run large --out sessions/large
uv run --offline --python 3.12 qwen4.py --rerank research/missing/search.json --out sessions/mac
```

Audit one file with `python missing.py audit --gpu sessions/gpu/scores.json` or substitute `--large` or `--mac`. A partial replay cannot qualify a rule across machines.

| Stage | Seconds | Peak GiB | Counter |
| --- | ---: | ---: | --- |
| [Embedding](index-usage.json) | 10.229 | 3.75 | Process RSS |
| [4B CPU](cpu-usage.json) | 109.829 | 8.45 | Process RSS |
| [4B RTX 5070 Ti laptop](gpu-usage.json) | 17.281 | 7.83 | PyTorch allocations |
| [14B CPU](large-usage.json) | 260.687 | 27.21 | Process RSS |
| [35B M5 Pro Mac mini](mac-usage.json) | 186.186 | 29.52 | MLX allocations |

These timings include loading after file verification. CPU jobs overlapped on separate cores. Memory counters, model sizes, precision and runtimes differ. Existing hardware handled the work with $0 for rental and paid inference. Electricity was unmetered.
