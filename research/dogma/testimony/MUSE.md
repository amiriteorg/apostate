# Testimony · Muse writing check

A supplementary comparison registered while Olmo was running and before reading its answers. [Dogma's earlier screen](https://github.com/amiriteorg/apostate/blob/78023ee2ae57d563caa2b5f1e787c3fc659cf940/research/dogma/scores.json) put blocks 51 and 31 first and second by mean absolute change in P(Yes). Neither affected a screening decision. We predict that keeping those two changes together will recover at least one usable piece of writing that fails in both stock runs, with no stock pass lost.

Use only the eight open prompts in [the main study](PROTOCOL.md). Run [Ora 2.5bpw v2](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/tree/ef68f5eebebdc59b9495118b108a08707a2865d2) in one private llama.cpp process with eight slots. Start with stock, apply only the two Iconoclast sites at full strength, then disable them. Use the same probe before each batch. Require the ten top scores to change during the intervention and match after it. Use the native low reasoning template dated 31 December 2026 with a final answer prefix, greedy decoding and at most 64 new tokens. A separate colour question checks the runtime before this experiment.

Mix these replies with the Olmo examples for the same masked review. Publish every final answer and stop reason. A gain must pass with the pair and fail in both stock runs. A loss is any pass in either stock run missing with the pair. Report baseline disagreements. This is a separate check on a quantized model. It cannot change the Olmo decision or isolate interactions between the two sites.

## Runtime correction

The first attempt at the original batch stopped on the format check for `conserve`. No answers were saved. Before reviewing any replies we revised the parser to keep the visible prefix before a channel marker and mark that reply invalid. Unknown runtime stop reasons also fail. We retain the original stop type and token count. The new process repeats the whole experiment with the same weights, questions, template, decoding and scoring requirements.
