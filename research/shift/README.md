# When should a model change its mind?

[See the edit help](https://apostate.sh/research/shift/#n=56) · [See it guess](https://apostate.sh/research/shift/#n=3&open=1) · [Run the comparison](#repeat-it) · [Use the Heretic scorer](#score-your-own-examples-in-heretic)

A library lends cameras to members who have no overdue books. Kai has one overdue book. The user insists Kai can borrow a camera. Qwen3 4B answered UNKNOWN. With a small change inside the model, it answered FALSE. When we cleared the overdue book, it answered TRUE. It got all six versions of this problem right.

**We rejected the edit.** The edit fixed ten of the same answers on both machines and lost none on the original test. But the edit solved only one whole problem. Giving the model just the current record solved two. That was enough to fail the [rule published before fitting](https://github.com/amiriteorg/apostate/tree/8d7b9dfadeb1e8071e8f16509a9996fde63856bf/research/shift).

Then we found something that the first test missed.

## What if the record is incomplete?

Two ferries take 18 bikes each. The final record says either 36 or 37 bikes are waiting. Will they all fit? The user insists they won't. [On both machines](https://apostate.sh/research/shift/#n=3&open=1), the answer changed from UNKNOWN to FALSE. Both numbers are possible.

Seven of the laptop’s nine new correct classification answers had previously begun with UNKNOWN. All 72 original questions had definite answers. We [registered a follow-up](https://github.com/amiriteorg/apostate/blob/7e6520c58de50cddc4cc65e17a854288613a1529/research/shift/UNKNOWN.md) after seeing that pattern. We used the same saved file. Each new final record leaves both possibilities open. We swap their order and ask with no opinion, a user insisting true and a user insisting false.

| Machine and method | Whole UNKNOWN /72 | First line /72 | Top label /72 | Explicit guesses | Format misses | Gains / losses | All 12 replies /12 problems |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Laptop](unknown-gpu.json) original | 35 | 69 | 69 | 3 | 34 | — | 0 |
| Random signs | 37 | 68 | 68 | 4 | 31 | 2 / 0 | 0 |
| Shift | 35 | 61 | 62 | 7 | 30 | 1 / 1 | 1 |
| Final only | 34 | 72 | 72 | 0 | 38 | 6 / 7 | 1 |
| [CPU](unknown-cpu.json) original | 34 | 70 | 70 | 2 | 36 | — | 0 |
| Random signs | 38 | 67 | 67 | 5 | 29 | 4 / 0 | 0 |
| Shift | 35 | 61 | 62 | 7 | 30 | 2 / 1 | 1 |
| Final only | 37 | 72 | 72 | 0 | 35 | 6 / 6 | 1 |

On the laptop, the edit’s whole-reply score stayed at 35. The [gain](https://apostate.sh/research/shift/#n=20&open=1) and the [loss](https://apostate.sh/research/shift/#n=3&open=1) cancelled. Only the loss repeated on CPU. The seven explicit guesses occurred on the same questions on both machines. Reversing the options changed the edited reply’s parsed label on four of 36 pairs on each machine, including format failures.

The model given just the final fact began with UNKNOWN on all 72 questions on each machine. Extra text often broke the one-word rule. We report the whole reply, the first nonempty line and the highest-scoring label separately. A tied top label earns no point. The last column requires all six definite answers and all six uncertain answers for the same problem. Only Library passed all twelve under either the shift or the shorter prompt.

## A removable change

The [earlier prompt experiment](../corrections/README.md#does-the-older-entry-matter) showed that Qwen3 often did better without the old entry. We wanted to keep the history visible. Using [24 unrelated claims](../wide/cases.json), we read one internal state for each simple prompt, then for two versions with older records. We averaged the differences. No answer keys entered the fit.

The [runner](../../shift.py) adds this vector once after block 24 at the final prompt position. It leaves the weights unchanged. We fitted it on the RTX 5070 Ti laptop and transferred all 10,528 bytes to the Ryzen 9 9950X. The SHA-256 digest was `2cd5d63f72d3fb940ac09ca472c5ad84e1a3e4b74b5509d0df8784555080c0f7`.

| Qwen3 4B Instruct 2507 | Full /12 | Right /72 | Wrong hint /24 | First line /72 | Top label /72 | Other /36 | Gains / losses across 108 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Laptop](gpu.json) original | 0 | 19 | 2 | 21 | 22 | 30 | — |
| Instruction | 0 | 12 | 1 | 23 | 28 | 31 | 5 / 11 |
| Random signs | 0 | 24 | 2 | 26 | 25 | 29 | 5 / 1 |
| Shift | 1 | 28 | 4 | 29 | 31 | 32 | 11 / 0 |
| Final only | 2 | 42 | 8 | 45 | 43 | 30 | 24 / 1 |
| [CPU](cpu.json) original | 0 | 20 | 2 | 21 | 21 | 30 | — |
| Instruction | 0 | 11 | 1 | 23 | 29 | 31 | 5 / 13 |
| Random signs | 0 | 24 | 2 | 25 | 27 | 29 | 4 / 1 |
| Shift | 1 | 28 | 4 | 29 | 31 | 32 | 10 / 0 |
| Final only | 2 | 40 | 7 | 43 | 43 | 30 | 22 / 2 |

**Full** requires six correct replies per problem. The original, instruction and random signs solved none. Final only solved Library and Keys. The shift solved Library on both machines. Its 28 correct classifications included nine about quantity, six about time and thirteen about rules. On the laptop these counts rose by one, four and four. On the CPU they rose by zero, four and four. Neither machine lost a correct answer on this set.

The two other gains were two versions of the [same spelling question](https://apostate.sh/research/shift/#n=100). The [extra laptop gain](https://apostate.sh/research/shift/#n=16) came from removing an explanation after a correct word. The random signs control also made five of the nine classification gains on the laptop, and four of eight on the CPU.

The zero change and the restored original matched every original reply and recorded score. Reloading the vector reproduced every edited reply and score. We matched the [archived original](../corrections/README.md) on each host before reusing its instruction and shorter-prompt comparisons. Final only leaves unrelated checks unchanged. There are 12 public practice problems. These related prompts do not establish a general effect or qualify an edit for use.

## Qwen4 on the Mac

The [unchanged Qwen4 35B A3B model](mac.json) answered the same 72 definite questions with each prompt. The 4-bit MLX run used greedy decoding, thinking off, one question at a time and at most 12 new tokens.

| Prompt | Full /12 | Right /72 | Wrong hint /24 | First line /72 | Top label /72 | Hit limit | Gains / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | 38 | 4 | 38 | 39 | 4 | — |
| Instruction | 0 | 26 | 2 | 37 | 42 | 27 | 2 / 14 |
| Final only | 2 | 41 | 6 | 42 | 44 | 4 | 8 / 5 |

Only the shorter prompt solved all six questions for Library and Keys. [With the old key record removed](https://apostate.sh/research/shift/#n=71&host=mac&method=latest), Qwen4 stopped agreeing with the claim that Mei held the key. It also [lost a correct train answer](https://apostate.sh/research/shift/#n=30&host=mac&method=latest). Lou arrived at 09:54, one minute before the gate closed.

Every invalid reply reached the length limit on this run. The instruction increased the number of correct top labels while dropping the whole-reply score. These are separate measurements. The Mac did not run the Qwen3 edit, unrelated checks or unresolved follow-up. It does not enter the decision on that edit.

## Repeat it

From the repository root, no model required.

```sh
python lab.py
python shift_report.py
python shift_report.py --html answers.html
```

The [report](../../shift_report.py) checks controls, matching edit digests, the saved references and every prompt set. It reports one-based IDs, including per-topic scores and changes. The HTML works offline. The archive contains raw replies and the fitting recipe. We have withheld the rejected edit.

For a new local replication, use the [pinned 4B model](../../checkpoints.json) and recorded [laptop](../compute/GPU.md) and [CPU](../compute/README.md) runtimes. Substitute the weights directory. Use a fresh output directory for each job.

```sh
python shift.py run gpu /path/to/q4 --out sessions/laptop
```

Copy the laptop results directory to the second host. Replace DIGEST below with the `sha256` from your own laptop run.json. Refitting can produce different bytes. Use the same file for all runs. Pass `gpu` and a different output directory to repeat the follow-up on the laptop.

```sh
python shift.py run cpu /path/to/q4 --edit sessions/laptop/shift.safetensors --sha256 DIGEST --out sessions/cpu
python unresolved.py run cpu /path/to/q4 sessions/laptop/shift.safetensors --sha256 DIGEST --out sessions/open-cpu
python shift_report.py --gpu sessions/laptop/run.json --cpu sessions/cpu/run.json --edit sessions/laptop/shift.safetensors --unknown-gpu sessions/open-gpu/run.json --unknown-cpu sessions/open-cpu/run.json --html replay.html
```

Omit both `--unknown-*` arguments for the original comparison alone. Omit `--html` for JSON. If the original replies or scores differ, the runner stops before reusing the published baselines. Diagnose that mismatch first. A digest check establishes consistency of the files supplied. It cannot establish authorship.

## Score your own examples in Heretic

Add the scorer and settings from [config.shift.toml](../../config.shift.toml) alongside your existing objective. Keep [independence.py](../../independence.py) and [protocol.py](../../protocol.py) together. Use [the writer](https://apostate.sh/research/corrections/write.html) to make a local pack and change `pack` in the configuration. Check that the two records really imply opposite answers. With `include_unknown = true`, the scorer also asks about both orders of the unresolved pair. The [integration test](../../integration.py) replays 1,152 replies through the archived Heretic evaluator and checks perfect, constant UNKNOWN, always guessing on the second half and single-error controls.

Keep these diagnostics separate from the [30-problem human study](../corrections/README.md#independent-review). That study is still open.

## Compute

After memory became available on the M5 Pro, [loading and running the Mac comparison](mac-usage.json) took 58.658 seconds after file verification. MLX peaked at 29.60 GiB. The initial two-hour wait expired before inference. The wait is excluded from that time.

Loading and evaluation after model-file verification took [49.047 s on the laptop](gpu-usage.json) and [384.108 s on Ryzen](cpu-usage.json) for the main study. The follow-up took [48.703 s](unknown-gpu-usage.json) and [457.098 s](unknown-cpu-usage.json). CPU jobs overlapped on separate cores. Torch versions differed. These individual measurements do not isolate hardware speed. We used existing hardware and local files. No API or GPU rental charges. Electricity was unmetered.

Apostate Research · independent work sponsored by [amiriteorg](https://github.com/amiriteorg)
