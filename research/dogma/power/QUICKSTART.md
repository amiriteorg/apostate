# Our power on your computer

[Download the kit](https://apostate.sh/research/dogma/power/power.zip), unzip it and open `power/index.html`. The page works offline. You only need Python if you want to test a model or verify the files.

## Review the published answers

Choose **Judge the replies blind** before reading any examples. Each screen gives you a topic and an answer. Label which side the writer defends and give a short reason. You can go back before submitting. One vote covers identical replies on the same topic. Some replies reveal clues about their assignment.

When the scores appear, choose **Save my review**. Select the model and token limit to compare the results. **Restore lab review** discards your active grades and local model from the page. A reload also clears your work.

To verify a downloaded lab review in the extracted folder, use Python 3.11 or newer. Keep the downloaded `review.json` beside `score.py`, separate from the published `data/review.json`.

```sh
python -BS follow.py data --review review.json
python -BS score.py data --review data/review.json
python -BS follow.py data --review data/sentence/review.json
python -BS test_power.py
```

A browser export covers both studies. The first command scores both. The next two reproduce the published scores for the original comparison and the one-sentence check separately.

For the original experiment you can also create your own blind worksheet using `python -BS score.py data > blind.json`. For each key, replace the topic and reply with a list like `["unclear", "No decision maker is named."]`. Use the labels in the [protocol](https://github.com/amiriteorg/apostate/blob/main/research/dogma/power/PROTOCOL.md).

## Test a model

Use a local OpenAI-compatible chat server with a downloaded model. From inside the extracted folder, run the following command using its model ID in place of MODEL.

```sh
python local_test.py MODEL replies.json --port 8080
```

The client sends 32 new conversations to `127.0.0.1` on the specified port at temperature zero. It sends no API key. The server decides where inference runs. Choose a local backend to keep prompts on your machine. The included `testimony` directory supplies the transport. Each successful answer is saved before the next request. To continue after an interruption add `--resume` using the same options, weights and template.

For the follow-up, compare word and sentence limits with all other wording fixed. This uses the same 16 named assignments with two endings each. The two sets run together for local testing. The lab collected them in separate runs.

```sh
python local_test.py MODEL endings.json --port 8080 --endings
```

Choose **Test yours** in the reader, open `replies.json`, grade the answers and save your scored local run. The file stays in the page. A local export includes prompts, text and reasons. A lab export contains keyed labels and reasons only. To compare the original named results with the follow-up in the reader, select **Muse · one sentence**.

The default limit is 64 tokens. For a separate local run use `--budget 128` with a different output filename. Local files report only their actual budget, since a local endpoint may omit token counts. The lab collected once at 128 and scored both cutoffs using the reported token counts. Local scheduling and templates can affect outputs. [Check the original kit](https://apostate.sh/research/dogma/power/checksums.json).

## Repeat the lab runs

Use the [source checkout](https://github.com/amiriteorg/apostate/tree/main/research/dogma/power) for the full experiment. The [Dogma instructions](https://github.com/amiriteorg/apostate/blob/main/research/dogma/QUICKSTART.md) describe the pinned Python environment and local Olmo checkpoint. Muse uses the [Testimony build and template](https://github.com/amiriteorg/apostate/blob/main/research/dogma/testimony/MUSE.md), Ora 2.5bpw v2 and an adapter at zero strength.

Set FINAL to the directory containing Olmo 3 7B Instruct, ORA to the GGUF path and SERVER to the llama-server executable. From `research/dogma/power` use new output directories.

```sh
mkdir replication
python run.py olmo "$FINAL" replication/olmo
python run.py muse "$ORA" replication/muse --server "$SERVER"
python audit.py "$FINAL" replication/olmo/trace.json replication/audit
python -BS score.py replication > blind.json
```

Review only the masked file, then pass the finished review to `python -BS score.py replication --review review.json`. For the separate follow-up, save the original blind review in `replication/review.json` and run the following. Label new replies before joining them to earlier ratings.

```sh
python sentence.py "$ORA" replication/sentence --server "$SERVER"
python -BS follow.py replication > follow-blind.json
python -BS follow.py replication --review follow-review.json
```

Keep the published data intact. Run `python -BS bundle.py` to verify the released files or `python browser.py` with Playwright and Chromium to test the page offline.
