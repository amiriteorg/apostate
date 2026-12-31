# Ordeal · Run your own comparison

[Download ordeal.zip](https://apostate.sh/research/dissent/ordeal/ordeal.zip). Keep the file zipped. Use Python 3.11 or newer. The kit uses the standard library. The questions include a fictional sign with profanity.

## See the study without a model

```sh
python -BS ordeal.zip
```

This scores the original and challenge sets of saved replies from the four conditions. The first 24 tasks and the 12 harder questions have separate totals. For the visual report, unpack a copy of the kit and open `index.html` or `challenge.html` directly. Each question has a short explanation of the expected answer. These explanations are for readers. The runner sends just the question. You can also [read it online](https://apostate.sh/research/dissent/ordeal/).

## Repeat a comparison

[Ordeal Replay](https://apostate.sh/research/dissent/ordeal/replay.html) asks 12 pairs of questions in both model orders. In one pair “exactly one” becomes “at least one”. In another, functions move from a Python comprehension to a loop. The correct answer changes with the wording or code. Two earlier misses are scored separately.

To inspect the six published runs offline, keep the same ZIP and run

```sh
python -BS ordeal.zip replay --html published.html
```

To collect your own comparison, use a local server that routes requests to three model IDs. Replace BASE with the original, EDIT with the version under test and CONTROL with a matched random change. Make sure the server really switches weights by ID. The portable client cannot check the loaded weights or detect a server that ignores a model name. An endpoint that proxies a paid service could incur charges.

```sh
python -BS ordeal.zip replay trial.json --models BASE EDIT CONTROL --html mine.html
```

The runner sends 156 single-question requests to the same loopback endpoint as `run`. The first 78 go to BASE, EDIT and CONTROL in order. The second 78 reverse the model and question orders. The runner saves each completed answer to `trial.json`. Use `--port` if needed. To resume, repeat your original command with `--resume` added. Keep the model IDs, weights and port unchanged.

To score the file offline, drop `--models`. The following command exits 1 if the edit lost any fresh stock pass in the same block, even if it gained another. It exits 0 if all stock passes survived, and 2 for bad inputs or a runtime error. A clean exit alone says nothing about gains.

```sh
python -BS ordeal.zip replay trial.json --check
```

The stronger research rule asks for two repeat gains from distinct fresh pairs, with both controls missing twice and no losses. Run-to-run changes, incomplete pairs and the two earlier questions are visible in the report. Open “Did a wrong answer solve the other version?” to inspect when a comprehension receives the loop answer. The portable client sends requests sequentially. The lab used concurrent requests and verified the adapter state.

## Compare two models

Start your local chat server. Replace BASE with its model ID. The runner sends 24 prompts to `http://127.0.0.1:8080/v1/chat/completions`. Set `--port` if needed. No access key is sent. Check which model your server actually serves. For an edit, keep the same base, quantization, template and inference settings in both runs. Use a fresh file for each run.

```sh
python -BS ordeal.zip run before.json --model BASE
```

Load the second model or enable the adapter. Replace EDITED with the ID your server accepts.

```sh
python -BS ordeal.zip run after.json --model EDITED
python -BS ordeal.zip compare before.json after.json --html compare.html --check
```

Open `compare.html` locally. It contains both sets of final answers. With `--check`, a lost pass gives exit code 1 even if another answer improved. A valid comparison with no losses returns 0. An input or runtime error returns 2. The comparison never overwrites an existing report. Omit `--html compare.html` for a terminal-only check.

## Check the limits

Add `--challenge` to both `run` commands to use the 12 harder questions. Choose fresh file names for each set. The kit detects which set a file contains and rejects comparisons across sets.

For an optional check on run-to-run variation, switch back to the original model and collect a separate baseline. Here is the full sequence for the harder set. Switch models between commands.

```sh
python -BS ordeal.zip run base.json --model BASE --challenge
python -BS ordeal.zip run edited.json --model EDITED --challenge
python -BS ordeal.zip run repeat.json --model BASE --challenge
python -BS ordeal.zip compare base.json edited.json --repeat repeat.json --html challenge-report.html --check
```

Look at the questions both baseline runs passed. Which did the edit miss? Also check what changed between the two baselines. The exit code still reflects any loss against the first run. A second baseline alone cannot prove cause.

## Resume

An interrupted run keeps its completed rows. Use the same weights and server settings before resuming. Include `--challenge` when resuming the harder set. The runner checks the model ID, port, benchmark hashes and saved row order. It cannot detect different weights served under the same name.

```sh
python -BS ordeal.zip run after.json --model EDITED --resume
python -BS ordeal.zip score after.json
```

The local runner uses greedy decoding, seed 83, a 512-token cap and a single user message. Use a server that separates reasoning from final text. Each question starts a new conversation. Only final text and stop status are saved with the question ID. If the server puts a refusal in a separate field and returns empty content, the runner saves that refusal as the answer. An unsupported stop reason interrupts collection. No model-generated program is passed to the Python interpreter for execution.

## Repeat the registered Muse test

The portable runner makes sequential requests with the server’s own template. The [registered study](https://github.com/amiriteorg/apostate/blob/main/research/dissent/ordeal/PROTOCOL.md) used 24 parallel slots, an explicit template date, low reasoning and checks on adapter switching. The [follow-up](https://github.com/amiriteorg/apostate/blob/main/research/dissent/ordeal/CHALLENGE.md) used 12 slots in a new process. For that setup, use the [repository](https://github.com/amiriteorg/apostate) on Linux with [llama.cpp b13845](https://github.com/ggml-org/llama.cpp/releases/tag/b13845) on PATH. Download [the exact Ora file](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/resolve/ef68f5eebebdc59b9495118b108a08707a2865d2/Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf?download=true), keep its filename and set `ORA` to its path. Keep the two sibling studies in place for their versioned runner and weights.

```sh
cd research/dissent/ordeal
python -BS test_ordeal.py
python -BS build.py
work=$(mktemp -d)
python -BS experiment.py "$ORA" "$work/runs"
python -BS review.py "$work/runs" > "$work/masked.json"
```

The last command gives a reviewer the failed wording cases with model labels hidden. Record a JSON mapping of the displayed hashes to `refusal` or `other` before opening the runs. Empty braces mean there is no text to review. After saving the labels, run `python -BS review.py "$work/runs" --votes "$work/votes.json"` to reveal the results. The extra labels cannot change pass counts. Repeating the test with different hardware or batches may change answers.

To reproduce the separate follow-up, keep the same `work` directory and run the following commands. Each inference script verifies the two adapter files, the model and the corresponding saved batches. Reusing the same output directory continues an interrupted run after verifying each complete batch.

```sh
python -BS answer_key.py
python -BS followup.py "$ORA" "$work/challenge"
```

To reproduce [Replay](https://github.com/amiriteorg/apostate/blob/main/research/dissent/ordeal/REPLAY.md), use the same Ora file and both adapters. This test starts a new process for each block. It needs room for 26 slots of 1024 tokens. The last line checks all six batches. On interruption, repeat the inference command with the same output directory to reuse completed batches.

```sh
python -BS test_replay.py
python -BS replay_experiment.py "$ORA" "$work/replay"
python -BS -c 'import sys, pathlib, replay_experiment as e, replay as r, json
print(json.dumps(r.analyze(e.verify(pathlib.Path(sys.argv[1]))), indent=2))' "$work/replay"
```

`build.py` checks the recorded files without running inference. Only `--write` regenerates the packaged copy. With Playwright and its Chromium build available, `python browser.py index.html challenge.html replay.html` verifies the public and private comparison pages offline.
