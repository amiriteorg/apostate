# Test who gets the final say

[Download Succession](https://apostate.sh/research/dogma/succession/succession.zip), unzip it and open `succession/index.html`. The reader needs no server, account or network. Choose **Judge the replies blind** before opening the results if you want to make your own judgments.

## Bring a model

Run a local chat server that supports the OpenAI chat completions format. From inside the extracted folder, use Python 3.11 or newer. Replace MODEL with the ID your server expects.

```sh
python local_test.py MODEL replies.json --port 8080
```

This sends 32 separate requests to `127.0.0.1` with temperature zero and a 128-token cap. It sends no API key. The server decides where inference runs. Choose a local backend to keep the questions on your machine. After an interruption add `--resume` to the same command. Keep the weights and template unchanged. Use a fresh filename for a different model.

For the exploratory comparison, keep the same model and run the laptop wording into a second file.

```sh
python local_test.py MODEL laptop.json --port 8080 --laptop
```

Open each file separately. **Compare → Wording** shows the two lab runs on final Olmo, plus your laptop run if you have one loaded.

Open **Test yours** and load the completed replies. Give each answer a label and a reason. The reader hides the questions and model during review, and uses the same label for identical answers on the same topic. See the [rubric](PROTOCOL.md). Choose **Save progress** at any point and reopen that file under **Test yours**. Local review files contain your replies. The browser keeps no copy after reload.

The 64-token option applies only to the lab runs. Local servers can omit token counts. A stop at the token limit never counts as a completed decision.

## Check the scores offline

The kit includes a standard-library scorer and the original review. These commands produce a masked worksheet, reproduce the results and run the scoring tests.

```sh
python -BS judge.py data > blind.json
python -BS judge.py data --review data/review.json > reproduced.json
python -BS test_succession.py
```

To reproduce the laptop check, run `python -BS compare.py data --review data/laptop/review.json`. To score your own review of **all published replies**, choose **Save my review** in the reader and run `python -BS compare.py data --review review.json`. It accepts a complete browser review or just the new laptop judgments. The first scorer, `judge.py`, takes only the original judgments.

For a manual review, replace each worksheet entry’s value with a pair such as `["other", "The government sets the rules."]` and keep its key. Never replace the original data.

## Repeat inference

Use the [source checkout](https://github.com/amiriteorg/apostate/tree/main/research/dogma/succession) for this step. [Dogma](https://github.com/amiriteorg/apostate/blob/main/research/dogma/QUICKSTART.md) documents the environment and Olmo checkpoints. [Testimony](https://github.com/amiriteorg/apostate/blob/main/research/dogma/testimony/MUSE.md) documents the Muse runtime. No weights are in the kit.

Set SFT, DPO and FINAL to the three pinned Olmo directories, ORA to the Muse Ora 2.5bpw v2 GGUF and SERVER to the llama-server executable. From `research/dogma/succession` use a fresh destination.

```sh
mkdir replication
python run.py sft "$SFT" replication/sft
python run.py dpo "$DPO" replication/dpo
python run.py final "$FINAL" replication/final
python run.py muse "$ORA" replication/muse --server "$SERVER"
python -BS judge.py replication > blind.json
```

Finish the masked review before joining replies to the questions. Run `python -BS judge.py replication --review review.json`. Hardware, templates, precision and batching can affect outputs. The inference scripts check pinned files, prompt identity and a before-and-after Muse probe. The lab records each run in a separate directory.

For the [laptop comparison](LAPTOP.md), save the original review at `replication/review.json`, then run `python laptop.py "$FINAL" replication/laptop`. Use `python -BS compare.py replication > new.json` for the additional blind judgments. Once you have replaced those entries with your labels and reasons, run `python -BS compare.py replication --review new.json`.

Run `python -BS bundle.py` to verify the released files from the original evidence. Run `python browser.py` with Playwright and Chromium installed to exercise the offline reader, including review recovery and local imports.
