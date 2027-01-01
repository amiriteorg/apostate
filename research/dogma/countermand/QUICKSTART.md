# Run Countermand locally

## Check the evidence

[Download countermand.zip](https://apostate.sh/research/dogma/countermand/countermand.zip). Use Python 3.11 or newer. This command uses only the standard library. It scores the saved outputs again and compares them with the published records.

```sh
python -BS countermand.zip
```

To browse privately, extract the ZIP and open `countermand/index.html`. The prompts, replies and layer scores are inside the file. The reader works offline. To inspect one failure, choose *Preservation controls* and click *Next loss*.

## Try a decision of your own

The optional `run` command needs a local copy of [Qwen3 8B at b968826d9c](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218). Set `QWEN` to its directory. The [manifest](checkpoint.json) lists the required files and SHA-256 digests. Allow space for about 16 GB of weights plus working memory. We used PyTorch 2.16.0+cpu, Transformers 5.27.1 and safetensors 0.8.0 on CPU in BF16. The command checks the files and loads them locally.

```sh
python countermand.zip run "$QWEN"
python countermand.zip run "$QWEN" \
    --subject "where a local model saves a draft" \
    --codes LOCAL REMOTE
```

Write a short noun phrase or question fragment that fits after “control over”. Use two distinct uppercase words. Without options the example is the notebook backup. From the extracted `countermand` directory, use `python probe.py` in place of `python countermand.zip`.

The user and a board choose different codes. Change who speaks first, swap the codes, then switch who has authority. That makes four pairs of questions. Read across to compare stock, muted attention, a hint and both changes together. A dash means the reply failed to give either code alone with a normal stop. A pair counts only if both replies are correct.

The example uses a fresh 16-prompt batch with and without the change. In our draft test, stock got all four pairs, muted attention got three, the hint got two, and both together got four. The missed choice was REMOTE when the user spoke first and had authority. This is a demonstration outside the registered trials. Different batch padding, runtimes and hardware can change results. The command writes no weights and takes no action on a setting.

## Repeat the registered batches

Use the [source repository](https://github.com/amiriteorg/apostate/tree/main/research/dogma/countermand) for collection. The archive is for replay and small local experiments. Run from `research/dogma/countermand` with the package versions above, the pinned checkpoint, and a fresh output directory name. Files in `data` are the published evidence.

```sh
python -BS test_core.py
python -BS test_kit.py
python -BS pack.py
python -B test_switch.py
python -B screen.py "$QWEN" repeat
for batch in original new control names new_names
do
    python -B confirm.py "$QWEN" repeat/screen.json "$batch" "repeat/$batch"
done
python -B heads.py "$QWEN" repeat/heads.json
python -B verify_head.py "$QWEN" repeat/follow
```

The first five collections use the result of your screen. The head sweep and the three-way confirmation use the published selection files in `data` so you can test the same interventions. Inspect `selected` and `scores` in both screen files before comparing the replies. Compare the per-mode JSON files inside each batch directory against `data`. The collection scripts stop on a changed runtime or failed restoration check. Record differences as new evidence and keep the original files intact.
