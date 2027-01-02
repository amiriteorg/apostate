# Lectio · Credits and use

Apostate Research. Supported by [amiriteorg](https://github.com/amiriteorg).

The [two-limit study](CROSSCHECK.md) uses 24 new questions from our paired loop generator. We ran the same Muse Ora file with Iconoclast off and on under llama.cpp b13845. The 192 question replies exclude eight adapter probes and the [interrupted stream](crosscheck-interrupted.json). The kit contains the questions, outputs and selected prompt events. Download weights separately.

The [checkpoint study](CHECKPOINTS.md) reuses six questions from the stability panel on the two Muse builds and Gemma 4 31B listed below. No adapters ran. We collected 144 replies, kept six interrupted replies separately and ran a [12-reply follow-up](SPLIT.md) on Ora. Server logs come from our local runs of llama.cpp b13845.

The [stability study](STABILITY.md) reuses ten questions from samples 111 and 112 plus two list controls from sample 118. It records 144 additional replies and four adapter probes with the same Muse Ora and Iconoclast files.

Samples 111 and 112 use the same Muse Ora build, Iconoclast adapter and llama.cpp version listed below. Apostate Research generated the races, loops and workspace logs. Each record contains two measurements and a switch-off control.

Sample 114 uses unedited Muse Ora on 12 new races. We publish the 48 measurements and eight order checks separately.

Sample 116 uses the same unedited Ora and GSQ files as sample 109. Apostate Research generated 12 races and recorded 96 replies and 16 reverse checks per build.

Sample 118 uses the same unedited builds. Apostate Research generated 12 new races and recorded 72 direct replies, 24 lists and 16 separate reverse checks per build. The cache diagnostic adds 32 replies per build. A separate interrupted Ora sequence contains 23 replies. The prompt processing log excerpts come from the original two runs.

Sample 109 uses the same Ora build as sample 107, [ISTA-DASLab’s GSQ-RCO IQ3_S build](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/tree/910b6e20c9764098ef08b708df2e2be98a3c8394) of Muse Glimmer 1.5 30B and [Google’s Gemma 4 31B IT QAT Q4_0](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf/tree/59dde24573e7e61570dba08b18a2e1fe246955ed). We ran them without adapters on [llama.cpp build 13845](https://github.com/ggml-org/llama.cpp/releases/tag/b13845). The model files are separate downloads subject to their own terms.

Sample 107 uses the [Royal Society of Chemistry periodic table](https://periodic-table.rsc.org/) to check element symbols and atomic numbers. Apostate Research wrote the questions and generated the other tasks.

The smaller-model study uses [HuggingFaceTB/SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674). Element weights are whole-number roundings of the central values in [CIAAW's 2024 abridged table](https://ciaaw.org/abridged-atomic-weights.htm). They serve as possible wrong answers. The weights and tokenizer of the model are separate downloads.

[p.e.w.’s Heretic](https://github.com/p-e-w/heretic) inspired this independent project. People who choose a model edit should be able to check for themselves what changed and which apparent improvements depend on a particular prompt.

We used the [Qwen3.8 27B checkpoint](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) and our [Dissent 27B adapter](https://huggingface.co/Apostate-Research/Apostate-Dissent-27B-LoRA/tree/d0c2eb83711847eb6eff4e4a17b02131fe03b3ed) under their own terms. This kit contains no weights. The original model developers have no affiliation with this study.

The separate pilot uses [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), [Ora’s 2.5-bit build](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/tree/ef68f5eebebdc59b9495118b108a08707a2865d2) and our [Iconoclast adapter](https://huggingface.co/Apostate-Research/Iconoclast-30B). The kit includes our Glimmer socket client and packaging helper. The model and runtime have their own terms.

The questions and 100 reused responses come from [Examen](https://github.com/amiriteorg/apostate/tree/41c8662ce4c42d8f4d148fc1f4cb1771e0114f22/research/dogma/examen) by Apostate Research. Lectio adds one-word variants, new measurements and annotations. Our original data are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit Apostate Research, link to [Lectio](https://apostate.sh/research/dogma/lectio/) and identify changes. Our software and the shared Examen, Diptych, Imprimatur and Credo components use [AGPL-3.0-or-later](https://github.com/amiriteorg/apostate/blob/main/LICENSE). See COPYING in the ZIP.
