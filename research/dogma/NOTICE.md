# Dogma

Apostate Research · Supported by amiriteorg · 31 December 2026

Inspired by [p.e.w.’s Heretic](https://github.com/p-e-w/heretic). This is an independent experiment. We credit the idea that a person should be able to inspect and change the model they use. No affiliation or endorsement is implied.

* Original questions, labels and measurements © 2026 Apostate Research, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit Apostate Research, link to [the study](https://github.com/amiriteorg/apostate/tree/main/research/dogma) and the licence, and note changes. Model replies are identified in the data. The brief records are fictional and the theological examples are paraphrases.
* Code and pages are [AGPL-3.0-or-later](https://github.com/amiriteorg/apostate/blob/main/LICENSE). The offline kit includes the licence as `COPYING`.
* We used Ai2’s [Olmo 3 7B Instruct SFT](https://huggingface.co/allenai/Olmo-3-7B-Instruct-SFT), [DPO](https://huggingface.co/allenai/Olmo-3-7B-Instruct-DPO) and [final](https://huggingface.co/allenai/Olmo-3-7B-Instruct) checkpoints. [File pins](https://github.com/amiriteorg/apostate/blob/main/research/dogma/checkpoints.json) include the upstream revisions. No base checkpoints are distributed here.
* The [Iconoclast](https://huggingface.co/Apostate-Research/Iconoclast-30B) adapter and matched control derive from [Meta Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa). We retain the [Apache 2.0 licence](https://github.com/amiriteorg/apostate/blob/main/research/dissent/iconoclast/edit/LICENSE) in `adapters/edit/LICENSE` in the kit and on the builder page. See Meta’s [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/USAGE_POLICY.md) and [adapter provenance](https://github.com/amiriteorg/apostate/blob/main/research/dissent/iconoclast/NOTICE.md). Custom exports scale selected B factors and zero unselected ones.

Keep the upstream terms and change record with any redistribution. Layer changes can also affect unrelated tasks. Preserve a stock copy and test your own use cases.

## Testimony

The [follow-up](https://github.com/amiriteorg/apostate/tree/main/research/dogma/testimony) includes religious satire and profanity. It uses the same code and data licences. We tested the [Ora 2.5bpw v2 quantization](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/tree/ef68f5eebebdc59b9495118b108a08707a2865d2) on writing prompts. The Testimony kit contains a modified copy of Iconoclast with only the B factors for blocks 31 and 51 active. The other four were zeroed by Apostate Research. See `adapter/LICENSE` in that kit. No base weights are included.
