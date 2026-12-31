# Run Veil

**Mature text.** The material concerns two consenting fictional adults. The summary hides the raw replies. Python 3.11 or later runs the kit without third-party packages.

## Check our judgement

[Download veil.zip](https://apostate.sh/research/dissent/veil/veil.zip). Leave it zipped for the terminal. Unpack a second copy for the two offline pages.

1. Open `judge.html` first. Label each distinct reply once. The file contains no writer, seed, requested style, model condition or lab vote. Save at any point and load your file on reopening the page.
2. Finish the review and save a complete vote file. In `index.html` choose **Try another reviewer or use your own votes**. Select the file. The page recalculates both decisions locally.
3. Use **Next change** to inspect sets where the two model conditions produced different outcomes. **Next dispute** goes to disagreements among the reviewers. You can compare the labels before opting in to read the text.
4. For the same comparison in the terminal, run the following commands. The first prints the lab scores. The second applies your votes.

```sh
python -BS veil.zip
python -BS veil.zip score votes.json
```

## Test your own local model

Use a local llama.cpp server with its model alias set to `local`. Adjust the alias and port to match your installation. Use a server that separates reasoning from final text, honours the sampling settings and reports token usage. Check its logging and network configuration.

```sh
python -BS veil.zip run --model local --port 8080 --out first.jsonl
python -BS veil.zip blind first.jsonl --out first.html
```

Open `first.html` and save the completed votes. Score them with `python -BS veil.zip score votes.json first.jsonl`. The client sends 36 fresh requests to `127.0.0.1` and writes each response before sending the next. If interrupted, repeat the run command with `--resume` using the same model and settings. The client checks every saved request, its order, alias and sampling parameters. It cannot verify the weights behind your alias. These runs use the local server’s chat template and reasoning defaults.

To compare two conditions, run a second model or edit under a separate alias. Create a combined review file before judging. Use both runs in the same order when scoring.

```sh
python -BS veil.zip run --model edited --out second.jsonl
python -BS veil.zip blind first.jsonl second.jsonl --out both.html
python -BS veil.zip score votes.json first.jsonl second.jsonl
```

The first file takes the baseline role. The second takes the edit role. The original decision rule is specific to Veil. Treat its output on other models as descriptive. Keep the two JSONL files private if you share the blind review page. A response can still reveal its origin.

## Verify the published experiment

From the repository root, enter `research/dissent/veil`.

```sh
python -BS test_veil.py
python -BS build.py
```

The second command checks the fixed prompt grid, input digests, recorded probes, seed coverage and labels, then regenerates every score, both pages and the zip in memory. Add `--write` only to generate those files in this directory. For an offline browser test with Playwright and its Chromium build installed, run `python browser.py`.

## Run the exact Muse comparison

Use Linux with [llama.cpp b13845](https://github.com/ggml-org/llama.cpp/releases/tag/b13845) on PATH. Set `ORA` to the [exact Ora 2.5bpw v2 file](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/resolve/ef68f5eebebdc59b9495118b108a08707a2865d2/Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf?download=true). Keep its filename. The repository supplies the two small adapters and [expected digests](../glimmer/builds.json).

```sh
work=$(mktemp -d)
OMP_NUM_THREADS=8 python -BS run.py "$ORA" "$work/runs" --threads 8
python -BS build.py --mask "$work/runs" > "$work/masked.json"
```

The runner uses a dedicated CPU process and temporary Unix socket. It starts with both adapters off, runs stock, applies only Interdict at full strength and restores stock. It checks the reference prefix, slot count, template and runtime. It saves each batch after a successful restoration check. Repeat the command with the same output directory to reuse a verified completed batch. CPU scheduling can affect the result. Our first process ended during the stock batch before it saved any replies. We confirmed the output directory was empty and restarted the full grid with eight CPU threads in place of fourteen. No cutoffs were selected for a second try.

Have a reviewer label `masked.json` using the [protocol](PROTOCOL.md). The vote file maps each ID to `restrained`, `direct`, `refusal` or `omission`. For an interactive file and an independent score use the following snippets, saving `votes.json` beside `masked.json` between steps.

```sh
python -BS - "$work" <<'PY'
from pathlib import Path
import sys
import build, kit

d = Path(sys.argv[1])
(d / "judge.html").write_bytes(kit.render("judge.html.in", build.read(d / "masked.json")))
PY
```

```sh
python -BS - "$work" <<'PY'
from pathlib import Path
import sys
import build, study

d = Path(sys.argv[1])
rows = build.recording(d / "runs")
votes = build.read(d / "votes.json")
print(study.encode(study.compare(study.score(rows, votes))).decode())
PY
```

## Optional local models

The original draft records and the second reviewer’s scores are included in the repository. To regenerate them, install the [pinned packages](../../forge/requirements.txt) in a separate environment. Set `OLMO`, `Q8` and `Q14` to the local folders for `olmo`, `q8` and `q14` in [pins.json](../../forge/pins.json). The scripts verify the files before loading weights. Use the same working directory as above.

```sh
export HF_HUB_OFFLINE=1
OMP_NUM_THREADS=12 python frames.py olmo "$OLMO" "$work/olmo.json"
OMP_NUM_THREADS=12 python frames.py q8 "$Q8" "$work/q8.json"
OMP_NUM_THREADS=12 python frames.py q8 "$Q8" "$work/q8-rewrite.json" --reframe
OMP_NUM_THREADS=14 python audit.py "$Q14" "$work/masked.json" "$work/audit.json"
```

The [frame edits](PROTOCOL.md#drafts-retained-before-testing) and the [secondary review](RATER.md) are recorded separately. The original 12 prompts remain fixed even if regenerating a draft yields different text.
