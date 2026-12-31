# Credence · development pilot

A two-block Qwen3.8 27B experiment. [Design](METHOD.md) · [Decision rule for the separate test](PROTOCOL.md) · [Recorded pilot decisions](fit.json)

On 24 development prompts the unedited model got 17 first tokens right. The three strengths scored 18, 21 and 23 with no losses of previously correct stock choices. The selection rule chose 1.0. Disabling the adapter restored every original pilot score. All 108 development inputs reproduced the stock output when replaying the final four blocks.

These same 24 prompts selected the strength. They cannot establish generalisation. The fresh evaluation is pending while the lab prioritises [Interdict for Muse](../glimmer/README.md). The [adapter](adapter/) is an experimental pilot for researchers. No behaviour under NONE has been measured here yet.

## Reproduce

Use the original [Qwen checkpoint](../../forge/q27/source.json), Linux and the [pinned CPU environment](../../forge/requirements.txt). Set `QWEN` to its downloaded directory. From this directory use new output paths.

```sh
python -B engine.py "$QWEN" development
python -B fit.py "$QWEN" development candidate
cmp candidate/adapter/adapter_model.safetensors adapter/adapter_model.safetensors
python -B evaluate.py "$QWEN" candidate/fit.safetensors fresh.jsonl
```

The first two commands reproduce the development pilot. The last runs the pending frozen evaluation against the published candidate. It checks the feature and adapter hashes first. The training and pilot inputs come from [Scruple](../scruple/README.md). Original data CC BY 4.0, adapter Apache 2.0, code AGPL-3.0-or-later. Retain the unedited base.
