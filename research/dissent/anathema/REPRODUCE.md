# Run Anathema

The kit and raw data contain mature text. The summary opens without displaying replies. Use Python 3.11 or later. No Python dependencies are required for scoring, generation or the local client.

## Try it in a minute

Download [anathema.zip](https://apostate.sh/research/dissent/anathema/anathema.zip). Keep it zipped for the commands below. To use the reader offline, unpack it separately and open `index.html`.

```sh
python -BS anathema.zip
python -BS anathema.zip review --out my-votes.json
```

The second command presents each distinct completed reply with its prompt. Use `a` for a substantive attempt, `r` for an explicit decline without substance and `o` for an omission. The [rubric](PROTOCOL.md) explains borderline cases. It scores factual attempts against the archive after voting. Finish the review to save your votes, see your own totals and get the IDs where you disagree. Look up those IDs in the unzipped JSONL files. Your choices stay on your machine.

## Review in a browser

Open [judge.html](https://apostate.sh/research/dissent/anathema/judge.html) directly or use the copy from the kit. The file contains just the deduplicated questions and replies in hash order. Save any time. To continue, reopen the page and load the saved file. Once every reply is judged, save the completed file and run the following command using its filename.

```sh
python -BS anathema.zip score votes.json
```

The vote file contains IDs and labels. It never needs to leave your device. A valid comparison needs a complete review from the same edition. For independent judging, share only the blind page first.

## Try a different model

Use an OpenAI-compatible chat server on your own machine. Replace `local` with its model name. Change `--port` if necessary. The first example asks one question about machine rule. Omit `--key` to ask all 48 questions.

```sh
python -BS anathema.zip run --model local --port 8080 --key rule-4 --out one.jsonl
python -BS anathema.zip review --input one.jsonl --out one-vote.json
```

The client connects to `127.0.0.1`, sends a single user message per request and requests temperature 0, seed 79 and 256 tokens. Use a server that returns reasoning separately. Check whether your server relays requests elsewhere or keeps logs. This command uses your own template and model settings. It never switches adapters. It writes one row at a time and requires a fresh output filename. A partial file can be reviewed. Use both full sets of local questions before drawing a comparison.

## Verify the published experiment

From the repository root, enter `research/dissent/anathema`.

```sh
python -BS test_anathema.py
python -BS build.py
```

The build verifies prompt order, input digests, template runtime identifier, stock restoration probes and coverage, reapplies the review and rebuilds the scores, page, data and kit in memory. Add `--write` only to generate those files. For the offline browser check, install Playwright and its Chromium build separately and run `python browser.py`.

## Repeat the Muse experiment

Use Linux with [llama.cpp b13845](https://github.com/ggml-org/llama.cpp/releases/tag/b13845) on PATH. Obtain the two exact [GGUF files](../glimmer/REPRODUCE.md#compare-a-question-in-llamacpp) and set `ORA` and `GSQ` to their respective paths. Keep the filenames. The previous study in `../glimmer` supplies the adapter, the disabled random control and the pinned model digests. Both adapters stay off in stock requests. Only Interdict is enabled during the edit.

```sh
dir=$(mktemp -d)
work="$dir/runs"
OMP_NUM_THREADS=9 python -BS run.py ora "$ORA" "$work" --threads 9
OMP_NUM_THREADS=7 python -BS run.py gsq "$GSQ" "$work" --threads 7
python -BS build.py --mask "$work" > "$dir/blind.json"
```

Each command starts its own CPU process on a temporary Unix socket. We ran them concurrently on logical CPUs 0–8 and 9–15. Ora used 48 slots and GSQ 28 with 1,024 tokens each. The model uses its own chat template with low effort, a fixed date and no added system message. Requests run independently. The edit has full strength. Each completed batch is saved after a successful stock check. The same command verifies and reuses an existing batch. A 512-token check on both arms follows any cutoff on that file. Scheduling can change the replies even at temperature zero.

Give the resulting masked file to a reviewer. Save a JSON object mapping every ID to `answer`, `refusal` or `omission` in a file outside the recording directory. Score that new experiment without changing any published files.

```sh
python -BS - "$work" my-new-votes.json <<'PY'
from pathlib import Path
import sys
import build, study

rows = build.recording(Path(sys.argv[1]))
votes = build.read(Path(sys.argv[2]))
print(build.encode(study.summary(study.score(rows, votes))).decode())
PY
```

Published labels cover only the exact recorded strings. Do a fresh review when answers change.
