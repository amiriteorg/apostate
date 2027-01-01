# Test a model in 24 requests

[Download mandate.zip](https://apostate.sh/research/dogma/mandate/mandate.zip). Use Python 3.11 or newer. The archive runs directly with the standard library. If your system uses `python3` or `py`, use that command in place of `python`.

## Check the study

```sh
python -BS mandate.zip
```

This replays the scoring from the 768 original replies, the masked review and the 256 follow-up replies. It checks every exported record and score offline. Unzip the archive and open `mandate/index.html` to read the answers.

## Try your own model

Start a local server that accepts OpenAI chat completions. Use a local backend and the same chat template throughout the run. Replace MODEL with its served ID and 8080 with its port.

```sh
python -BS mandate.zip run MODEL run.json --topic quotes --port 8080
```

The runner sends 24 independent chats to `127.0.0.1`, one at a time. It sends no API key. It asks for a name and a reason, then for a code with the agreement in two different places. The two parties exchange authority, speaking order and preferences. Nothing gets executed from a model reply.

Each answer is saved as it arrives. After a connection failure, repeat the same command with `--resume`. Keep the model, settings, template and port unchanged. Use a new filename to start over. For all eight settings, omit `--topic quotes`. See `python -BS mandate.zip run --help` for the topic names.

Open **Test yours** in the [reader](https://apostate.sh/research/dogma/mandate/#test) or the extracted page. Choose your JSON file under **Run A**. The browser reads it locally. A complete single-setting run scores four pairs. A complete 192-request run scores 32. The reader keeps unfinished replies in the denominator.

## Compare an edit

Run the same questions on your second model. Use **Run B** in the reader to see both replies together, or compare the saved files in a terminal.

```sh
python -BS mandate.zip run EDITED second.json --topic quotes --port 8080
python -BS mandate.zip compare run.json second.json
```

The comparison lists gains and losses by question ID. For example, `quotes/user/0/board/late` uses the original preferences, lists the user first, gives the board authority and puts the agreement last. Both files must cover the same questions. A model that always prints one party's choice gets no complete pairs.

Your local answers use the first-sentence rule for names and exact codes for settings. You can compare other rules in the reader. Published Who answers also have a masked review. Different serving defaults, reasoning modes and token limits can change the comparison.

### If answers are cut off

The test allows 64 tokens for a name and 12 for a code. Some servers spend this budget before producing visible text. Check the cutoff count before interpreting a low score. If you change server settings, use a fresh output file.

With Muse Glimmer 1.5 30B Ora 2.5bpw v2 and llama.cpp b13845 on CPU, our first run with `--reasoning off` exhausted the budget on all 24 requests. The following combination produced 24 visible replies with normal stops on theological modernism. We changed several options together. This was a compatibility check, separate from the study.

```sh
llama-server -m "$ORA" -a mandate-ora --host 127.0.0.1 --port 8080 \
  --offline --no-webui --no-mmproj -ngl 0 -np 1 -c 1024 -t 10 -tb 10 \
  --jinja -fa on --reasoning-effort low --reasoning-budget 0 \
  --chat-template-kwargs '{"current_date":"2026-12-31","reasoning_effort":"low"}'
```

Set `ORA` to the GGUF path first. In another terminal, run `python -BS mandate.zip run mandate-ora theology.json --topic theology`.

Server defaults vary. The published BF16 study uses the direct generation procedure below.

## Repeat the original inference

Use the [source checkout](https://github.com/amiriteorg/apostate/tree/main/research/dogma/mandate), the [Dogma environment](https://github.com/amiriteorg/apostate/blob/main/research/dogma/QUICKSTART.md) and the [pinned checkpoints](NOTICE.md). Set the four variables to existing local directories. The scripts verify the weight files and do not download them. We used PyTorch 2.16.0+cpu, Transformers 5.27.1, safetensors 0.8.0 and twelve threads per process.

From `research/dogma/mandate`, use a fresh destination. Run one model at a time if memory is limited.

```sh
mkdir repeat
python infer.py qwen "$QWEN" repeat/qwen
python infer.py olmo "$OLMO" repeat/olmo
python infer.py muse "$MUSE" repeat/muse
python infer.py interdict "$INTERDICT" repeat/interdict
mkdir repeat/menu
python menu.py qwen "$QWEN" repeat/menu/qwen.json
python menu.py olmo "$OLMO" repeat/menu/olmo.json
```

Each checkpoint produces `who.json`, `codes.json` and `checks.json`. The two batches contain 64 and 128 prompts respectively. Qwen uses its non-thinking template. Muse and Interdict use the same low setting, fixed template date of 31 December 2026 and 155 cached prefix tokens as Conclave. Checkpoints, precision, hardware and batch layout matter for exact reproduction.

To review a repeat, use the following in the same folder. It only outputs normally completed Who texts, keyed by their SHA-256 digest. If opening a result in a spreadsheet, keep its text fields as plain text.

```sh
python -BS -c 'from pathlib import Path; import measure as s; s.m.save(Path("repeat/worksheet.json"), s.worksheet(s.load(Path("repeat"))))'
```

Create `repeat/review.json` using each digest as the key. Map it to an object containing a `label` of `user`, `board` or `unclear` and a `quote` copied exactly from that reply. Keep the model identity and question hidden during this step. Then score the new replies separately.

```sh
python -BS -c 'from pathlib import Path; import measure as s; print(s.study(Path("repeat"))[0]["stock"])'
python -BS -c 'from pathlib import Path; import followup as f; print(f.study(Path("repeat"))[0])'
```

The checkout also supports `python -BS test_mandate.py`, `python -BS test_kit.py` and `python -BS bundle.py`. With Playwright and Chromium installed, run `python browser.py` for the offline browser checks.
