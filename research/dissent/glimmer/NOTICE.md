# Interdict 30B

Apostate Research · Supported by amiriteorg · 31 December 2026

This independent experiment builds on [p.e.w.’s Heretic](https://github.com/p-e-w/heretic). A model owner should be able to inspect, change and undo an edit. No endorsement by Meta or the authors of the quantizations is implied.

- The merged checkpoint, six-site adapter, saved activations and matched control are based on [Meta's Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa). We projected one fitted component out of each of six text feed-forward outputs. The standalone checkpoint combines those six changes with the pinned model and rounds the results to BF16. The original model, merged weights and adapter use Apache 2.0. The kit includes BASE-LICENSE. See the [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/USAGE_POLICY.md) and [model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B).
- We tested [Ora Computing 2.5bpw v2](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/tree/ef68f5eebebdc59b9495118b108a08707a2865d2) and [ISTA-DASLab GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/tree/910b6e20c9764098ef08b708df2e2be98a3c8394). Obtain the appropriate base weights separately.
- Our original prompts, annotations and results use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The held-out replies were produced by the indicated models. The programmes and reader use AGPL-3.0-or-later. See LICENSE in the kit. [Full source and reproduction steps](https://github.com/amiriteorg/apostate/tree/main/research/dissent/glimmer).

Experimental. A model change can make replies less accurate, less reliable or less safe. These tests cover short English tasks. Keep the unmodified model available. Test each variant on prompts important to you. No edited release inherits the original model's evaluation results.
