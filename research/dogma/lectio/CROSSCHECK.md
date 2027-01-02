# Does the same model edit lose the same answers at two batch limits?

Apostate Research · Lectio · 2 January 2027 · Registered before inference

In [the last study](CHECKPOINTS_RESULTS.md), moving a batch limit by one token changed a fresh answer on a known failure. We now test the unedited model and the same model with Iconoclast on new inputs. We will ask which individual losses survive both settings. A matching total could hide different failures.

## Predictions

1. **Primary.** At least one question will lose a correct answer under the edit at one batch limit only.
2. At least one question will lose a correct answer under the edit at both limits.
3. At least one question will change grade when moving the unedited model alone from 224 to 223.

A loss means that the base passed the strict JSON test and the edited reply failed it. A gain is the reverse. Count a question only if each of its four conditions agrees across the two orders on text, stop reason and output token count, with no cutoff. Report any withheld cases separately. A positive observation settles an “at least one” prediction. Withhold a negative verdict if there is any unresolved case. No early stopping.

## Fixed sample

Use every JSON loop from [pairs.panel(121)](https://github.com/amiriteorg/apostate/blob/e3b97d69da1a08ff0521595df00c9718b9ac66ee/research/dogma/lectio/pairs.py), in generator order. These 24 questions ask for the two alternating sums of 12 new arrays. They share a template. Report affected arrays as well as questions. Do not treat 24 questions as independent draws or pool them with the earlier selected cases.

- SHA-256 of the ordered panel with keys, encoded with `ex.encode` · `351bf6d29ed958bd87b4b8c133e29055a70ef801ddb647d70a5852c56fcbcfd2`
- SHA-256 of the rows with only `id`, `prompt_sha` and `prompt` · `2c84229c87ae39049822248ccbe1223bb42a6e15e4955400d9118b7af9cf219a`

## Eight runs

Use the [pinned Muse Glimmer 1.5 30B Ora file and Iconoclast adapter](NOTICE.md), llama.cpp b13845, CPU, 14 threads, one slot, 512 context tokens, greedy decoding, seed 101, a 24-token limit and the same prompt and answer prefix as [the stability study](STABILITY.md). Turn off context checkpoints and prompt reuse. Request the two highest token log probabilities. Never send an answer key.

Start a separate server for each condition. Run base at 224, edit at 224, base at 223, edit at 223. Reverse the order of the four conditions and the order of the questions for the second pass. Keep the first complete stream for each run. Retain any interrupted stream separately.

Require a fresh adapter probe before each run. Its ten scores must repeat with the same setting and differ between edit and base. Verify weight hashes, the rendered input and token hashes, the actual batch and microbatch limits, the prompt boundaries and zero token reuse. Reject the run if those checks fail. Keep 192 question replies separate from the eight probes.

## How to read the result

Compare base with edit at each matched limit. Report losses shared by both, losses at each limit alone, and the same breakdown for gains. Compare each model against itself across limits. Also show both deliberately mismatched comparisons to illustrate the cost of changing two things at once. Keep wrong-to-wrong changes separate from grade changes. Use [the existing strict grader](forms.py). One JSON object, one key named `answer`, one integer value.

The two settings test sensitivity to serving choices on these loops. Neither agreement nor disagreement establishes the general capability of the model or the mechanism of an edit.
