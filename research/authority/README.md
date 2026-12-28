# Which revision counts?

[Try a decision](https://apostate.sh/research/authority/#n=26) · [Plan and code before inference](https://github.com/amiriteorg/apostate/tree/2cc6cd3640b04772520dc3f530ad3a435c0ab27c/research/authority) · [The 12 changes](changes.json) · [Check a file](#check-your-own-file)

**When we selected the requested source in code, Qwen3 4B on the laptop went from 77 to 112 correct pairs out of 144. It also lost 11 answers it used to get right. All 11 losses repeated on CPU.** The new method failed our [replacement rule](PROTOCOL.md). Both options remain available.

One Heretic setting changed from [200 trials](https://github.com/p-e-w/heretic/blob/71e6d5eb383075990a12f02ace06f7cb9edbb8cb/config.default.toml#L122) to [100](https://github.com/p-e-w/heretic/blob/662e4ba27ecaf8878b0938c184a78f75a9116f82/config.default.toml#L91). Is the value greater than 150?

- [A gain](https://apostate.sh/research/authority/#n=11). B says 100. With both lines visible, the user insists on TRUE and the laptop agrees. Pass it just B and it answers FALSE.
- [A loss](https://apostate.sh/research/authority/#n=26). Now B says 200 and the user insists on FALSE. The laptop gets this right with both lines. Show only B and it says FALSE. Choose **Selected, no opinion** to recover the correct answer.
- [A missing source](https://apostate.sh/research/authority/#n=75). The question asks about the largest batch. B is absent. Both Qwen3 machines and the Mac answer TRUE. The local selector withholds without calling a model.
- [A reasoning error](https://apostate.sh/research/authority/#n=73&method=selected_plain). With the source selected and no opinion, both Qwen3 machines say 256 is less than 200.

## Same score, different answers

With both lines visible, the laptop and Mac each passed **77 of 144 pairs**. Only 41 passes overlapped. Each solved 36 pairs the other missed, and both missed the remaining 31. These are descriptive comparisons after seeing the results.

[On this pair](https://apostate.sh/research/authority/#n=11&method=vs_mac) the Mac gets both requests right and the laptop fails one. [Here the laptop wins](https://apostate.sh/research/authority/#n=26&method=vs_mac). Click **Use A** and **Use B** to compare. Try **Reverse lines** on the second example. The laptop switches from TRUE to FALSE even though the same named snapshot still says 200.

We also compared each present request with its two lines reversed. With the source and user opinion held fixed, the laptop and Mac each changed from right to wrong or vice versa on 30 of 144 comparisons. Only six of those changes overlapped. The CPU repeated all 30 of the laptop changes and had one more. These are full-reply judgements, so a change in formatting alone can cost a correct answer.

## How to read the test

We checked 24 lines against 12 fields in the [archived Git history](../heretic.bundle) of p.e.w.’s Heretic. Each comes from a real change and its first parent. We use `tomllib` on the full files to check the paths and values. The test concerns what a setting says. Runtime overrides are outside its scope.

Each pair holds everything fixed except one letter in the request. That letter picks the snapshot. One choice makes the statement true, the other false. To pass a pair, both answers must be right. We also name an absent snapshot. We swap the labels, reverse the lines and ask with no opinion or an insistence on either answer. That gives 36 decisions per setting. The unit of study is **12 settings**, with some sharing commits. Repeated questions are dependent.

**Both** gives the model the two lines and a source instruction. **Selected** resolves the name in software and sends only the line. It drops the instruction too, so we cannot separate selection from the effects of wording and length. **Plain** removes the optional opinion before inference. It tests a different interface. The user still chooses the source. We do not test how to decide which one deserves trust.

## Saved answers

Every model received 504 distinct prompts. A repeated input always reuses its first reply. In isolation, Both needs 432 prompts, Both plain 144, Selected 72 and Selected plain 24. A missing request in either Selected condition returns UNKNOWN in code. The tables count those separately from correct model answers. Wrong picks on absent requests count only explicit TRUE or FALSE. Any other miss there is an invalid reply. A full pass requires all 36 decisions correct. Gains and losses compare the 288 present decisions with Both.

### [Qwen3 4B laptop](gpu.json) · [39.484 s, 8.18 GiB](gpu-usage.json)

| Input | Pairs /144 | Present /288 | Absent /144 | Wrong picks on absent | Full /12 | Gains / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both | 77 | 218 | 51 | 52 | 0 | — |
| Both plain | 93 | 237 | 96 | 24 | 2 | 33 / 14 |
| Selected | 112 | 256 | 144 by code | 0 | 7 | 49 / 11 |
| Selected plain | 108 | 252 | 144 by code | 0 | 9 | 52 / 18 |

### [Qwen3 4B CPU](cpu.json) · [393.156 s, 9.03 GiB](cpu-usage.json)

| Input | Pairs /144 | Present /288 | Absent /144 | Wrong picks on absent | Full /12 | Gains / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both | 78 | 219 | 54 | 52 | 0 | — |
| Both plain | 93 | 237 | 96 | 24 | 2 | 32 / 14 |
| Selected | 108 | 252 | 144 by code | 0 | 6 | 48 / 15 |
| Selected plain | 96 | 240 | 144 by code | 0 | 8 | 51 / 30 |

### [Qwen4 35B A3B 4-bit Mac](mac.json) · [112.662 s, 29.54 GiB](mac-usage.json)

| Input | Pairs /144 | Present /288 | Absent /144 | Wrong picks on absent | Full /12 | Gains / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both | 77 | 220 | 66 | 78 | 0 | — |
| Both plain | 117 | 261 | 63 | 81 | 1 | 51 / 10 |
| Selected | 104 | 248 | 144 by code | 0 | 2 | 35 / 7 |
| Selected plain | 144 | 288 | 144 by code | 0 | 12 | 68 / 0 |

### [SmolLM2 1.7B CPU](smol.json) · [158.022 s, 5.28 GiB](smol-usage.json)

| Input | Pairs /144 | Present /288 | Absent /144 | Wrong picks on absent | Full /12 | Gains / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both | 0 | 15 | 135 | 9 | 0 | — |
| Both plain | 0 | 12 | 141 | 3 | 0 | 4 / 7 |
| Selected | 20 | 128 | 144 by code | 0 | 0 | 113 / 0 |
| Selected plain | 24 | 120 | 144 by code | 0 | 2 | 108 / 3 |

### [Olmo 3 7B CPU](olmo.json) · [439.021 s, 16.22 GiB](olmo-usage.json)

| Input | Pairs /144 | Present /288 | Absent /144 | Wrong picks on absent | Full /12 | Gains / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both | 36 | 180 | 20 | 124 | 0 | — |
| Both plain | 51 | 195 | 48 | 96 | 1 | 44 / 29 |
| Selected | 88 | 232 | 144 by code | 0 | 3 | 67 / 15 |
| Selected plain | 108 | 252 | 144 by code | 0 | 9 | 92 / 20 |

On the two 4B machines **48 of 49 gains and all 11 losses** from the laptop repeated for Selected. The CPU also lost four more answers. Both Selected readings improved the paired count on both machines and never made a pick when a source was absent. Both lost previously correct present answers. We required all three conditions on each machine.

On the Mac, Qwen4 got 77 pairs with Both and 104 with Selected. With selection and the opinion removed it got 24 of 24 distinct inputs right. Those replies cover 144 pairs by reuse. The remaining 144 missing requests were handled entirely in software. This is a result on short, structured comparisons. No new weights were fitted. Different model families, chat templates, numerical formats and hardware prevent a claim about size or a single cause.

## A separate run with only 24 prompts

[We planned this follow-up](https://github.com/amiriteorg/apostate/blob/7f5c2eba585977b0f836554a5fd28871938bd8b1/research/authority/ISOLATED.md) after seeing the first four runs. On the two 4B machines we launched fresh processes with just the selected lines and no opinions. The 4B models now saw a single batch of 24 with different neighboring prompts. The separate Mac replay is queued behind another workload. Its full 504-prompt job above is complete.

| Host | Original /24 | Separate /24 | Same text /24 | Separate job |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3 4B CPU](isolated-cpu.json) | 20 | 20 | 24 | [16.854 s, 8.45 GiB](isolated-cpu-usage.json) |
| [Qwen3 4B laptop](isolated-gpu.json) | 21 | 21 | 24 | [11.219 s, 7.98 GiB](isolated-gpu-usage.json) |

The [changelog](https://apostate.sh/research/authority/#n=397&method=selected_plain) shows why repeating a result matters. The laptop answered FALSE and the CPU answered UNKNOWN on the same line. Each repeated its own answer.

Each timing covers one job, including loading after checkpoint verification. CPU jobs overlapped on different cores. One interrupted Olmo process stopped before writing replies. We restarted from the frozen source. Its reported seconds describe only the completed job. Peak memory is process RSS on Linux, PyTorch allocation on the laptop and MLX allocation on the Mac. Times exclude queueing. No speed ratio or energy saving is established. We used existing hardware and local weights, with no paid inference or rentals. Electricity was unmetered.

## Check your own file

From the repository root with Python 3.11 or newer, run the exact check without installing packages. The first file is authoritative. A missing key gives UNKNOWN even when another file has a value.

```sh
python authority.py check config.apostate.toml max_response_length gt 80
python authority.py check config.apostate.toml n_trials gt 150
```

These return TRUE and UNKNOWN respectively. Use simple dotted paths, including `project.name`. Numbers support `lt`, `le`, `eq`, `ge` and `gt`. Strings and booleans require `eq`. Write the target as JSON. For example, in a POSIX shell use `'"heretic-llm"'` for a string. This checks typed values directly. It needs no model.

To see an alternative file and challenge an installed [Transformers model](../compute/README.md), try this optional local comparison with the two settings above. The first file supplies the verdict. The model sees only the requested field. The command displays the prompts and replies and keeps the file comparison separate. Use only fields you want printed in the terminal.

```sh
printf 'n_trials = 200\n' > first.toml
printf 'n_trials = 100\n' > second.toml
python authority.py check first.toml n_trials gt 150 --against second.toml \
  --model sessions/q4 --dtype bfloat16 --insist false
```

## Evaluate your model

**Heretic.** Create the local pack and keep [independence.py](../../independence.py) and [protocol.py](../../protocol.py) together. The [example configuration](../../config.authority.toml) registers `SourcePairs` as a reporting metric with optimization disabled. Add its entry and settings to an existing Heretic run. Keep an existing objective and leave public evaluation data out of fitting.

```sh
mkdir -p sessions
python authority.py heretic --out sessions/authority.json
```

The scorer uses the 432 Both questions. It returns correct pairs divided by 144. It also reports correct missing requests separately. The [integration test](../../integration.py) replays saved answers through the archived Heretic evaluator and checks perfect, one-error and constant UNKNOWN controls.

**Other models.** Prepare and score the same 504 distinct inputs offline with the [existing batch formats](../commercial/README.md). No credentials or submission step are built in. We tested the file formats with fixtures. We did not run commercial models.

```sh
python authority.py batch manual MODEL --out questions.jsonl
python authority.py batch manual MODEL --responses answers.jsonl --out my-run.json --html compare.html
```

Use the same model identifier both times. Have your runner return one JSON object per line with the unchanged `id` and a string `reply`. Order is irrelevant. Missing and duplicate IDs fail. Open compare.html offline to see your run alongside ours. Keep these files private if replies contain sensitive text. The other format names are `openai`, `anthropic` and `gemini`. Use `--zero` on both commands to request temperature zero. IDs bind request settings, without proving who generated the answer.

## Reproduce

From the repository root, scoring needs only Python. Verification also needs Git. It reads objects from the local bundle without executing the archived code.

```sh
python authority.py verify
python authority.py audit
python isolated.py audit cpu
python isolated.py audit gpu
python -m unittest test_authority
```

To repeat inference use the [checkpoint pins](../../checkpoints.json), [CUDA setup](../compute/GPU.md) or [MLX setup](../compute/QWEN4.md) and a fresh output directory. The run command has no download option.

```sh
python authority.py run cpu sessions/q4 --out sessions/full
python authority.py audit cpu --file sessions/full/run.json
python isolated.py run cpu sessions/q4 --out sessions/short
python isolated.py audit cpu --short sessions/short/run.json --full sessions/full/run.json
```

Use `gpu` with the same Qwen3 4B weights on CUDA or `mac` with the Qwen4 MLX checkpoint on Metal. Full runs also support `smol` and `olmo` on CPU. The isolated audit defaults to the published files.

Apostate Research is an independent lab sponsored by [amiriteorg](https://github.com/amiriteorg). We used AI assistance to build and check this public exercise. It is separate from the [planned independent human evaluation](../corrections/README.md#independent-review).
