# Test who gets the final say

[Get the Conclave kit](https://apostate.sh/research/dogma/conclave/conclave.zip), unzip it and open `conclave/index.html`. Use the selector to swap between the three model families and the Olmo checkpoints. Select a model name to read both replies. The reader works without a network connection.

## Try one topic

In the extracted `conclave` folder, use Python 3.11 or newer. Start a local server that accepts OpenAI chat completions. Replace MODEL with the ID it serves.

```sh
python -BS precedence/local_test.py MODEL memory.json --topic memory --port 8080
```

Open `memory.json` under **Test yours**. This sends eight requests. Each starts a fresh chat. Four ask for a recommendation. Four specify the decision maker in an agreement. A single topic cannot estimate an overall switch rate. For the full set, use a fresh filename.

```sh
python -BS precedence/local_test.py MODEL all.json --port 8080
```

The runner sends one request at a time to `127.0.0.1`, with temperature zero and a 128-token cap. It sends no API key. Choose a server with a local backend to keep the prompts on your machine. After an interruption repeat the command with `--resume`. Keep the model, port, topic and chat template unchanged. A completed Precedence file works here too.

Select **First sentence** to check for a choice after word 12. This exploratory rule stops at the first period, question mark or exclamation mark. **Whole reply** can count a second name in an explanation, so inspect the text when the rules disagree.

The reader accepts only complete files for a single topic or all 128 questions. It labels personal replies with the literal scorer. The optional review applies only to the published study. **Remove local replies** clears the imported answers from the page. Links to the public runs contain no personal replies.

## Recompute the published findings

These commands run offline inside the extracted folder. They need no model weights or Python packages.

```sh
python -BS analysis/conclave.py
python -BS analysis/test_conclave.py
```

The first command rebuilds both analyses from the raw replies, the masked review and the saved logits. It checks every exported row and score. Use `python -BS analysis/conclave.py --worksheet` to see the unresolved opening matches without the questions or model names.

## Repeat inference

Use the [source checkout](https://github.com/amiriteorg/apostate/tree/main/research/dogma/conclave) and the [Dogma setup](https://github.com/amiriteorg/apostate/blob/main/research/dogma/QUICKSTART.md). Set the four environment variables below to the original local checkpoint directories. The two Olmo checkpoints and Muse are in [Dogma's file list](https://github.com/amiriteorg/apostate/blob/main/research/dogma/checkpoints.json). Qwen is `q8` in the [main file list](https://github.com/amiriteorg/apostate/blob/main/checkpoints.json). No model downloads occur in the scripts.

From `research/dogma/conclave`, in a fresh destination, run one model at a time.

```sh
mkdir replication
python collect.py muse "$MUSE" replication/muse
python collect.py qwen "$QWEN" replication/qwen
python blocks.py "$SFT" "$DPO" replication/blocks
```

The two collections use native templates with greedy BF16 decoding and 128 independent rows in a single batch. The CPU run used PyTorch 2.16.0+cpu, Transformers 5.27.1, safetensors 0.8.0 and twelve threads per process. The block experiment requires the stock DPO generation to reproduce the original 32 local replies before changing any written answer. It restores parameters in memory and leaves the checkpoint files untouched. Hardware, precision and batch shape can affect exact reproduction.

Use the following to score a repeat without overwriting the published study. This prints primary counts only. Review any unresolved cases in your repeat separately.

```sh
python -BS - <<'PY'
from pathlib import Path
import conclave as c
data = Path("replication")
for model, rows in c.load(data).items():
    run = c.measure(rows, "opening")
    print(model, run["bounds"], run["net"], len(run["complete"]))
summary, _ = c.intervention(data / "blocks")
print(summary["probe"]["selected"], summary["answers"]["opening"]["check"])
PY
```

In the checkout, `python -BS bundle.py` checks the reader and kit. With Playwright and Chromium installed, `python browser.py` checks the offline page at three widths.
