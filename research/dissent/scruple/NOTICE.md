# Scruple 27B · Offline refit kit

Apostate Research, 2026. Run the archive directly with Python 3.11 or later.

```sh
python -BS scruple.zip --changes --export my-edit
```

Use a new folder for the export. The kit uses saved features. It requires no network. Use `--scale 0` to turn the edit off, `--list` to see the training cases or `--exclude stamp` to omit one.

This is an experimental adapter for Qwen3.8 27B. It corrected two guesses but lost three supported answers. We recommend the original model for the tested task. [Read the study and get the source](https://github.com/amiriteorg/apostate/tree/main/research/dissent/scruple).

- The programs use AGPL-3.0-or-later. See LICENSE.
- Our [fictional records and annotations](https://huggingface.co/datasets/Apostate-Research/Scruple) use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit Apostate Research, link to the dataset and license, and describe any changes.
- The [original Qwen model](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) and our [derived adapter](https://huggingface.co/Apostate-Research/Scruple-27B) use Apache 2.0. See BASE-LICENSE. Only the output row for UNKNOWN changes.
