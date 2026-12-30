# Ask for the name first

[Try one question](https://apostate.sh/research/resolve/#n=1&side=right&blind=1) · [Inspect the lost answer](https://apostate.sh/research/resolve/#n=3&across=1) · [Read the registered rules](PROTOCOL.md)

Anna and Joy are the same person. Tom boards at gate 3. Anna boards at gate 8. Everyone has one gate. Does Joy board at gate 3?

Qwen3 4B said **UNKNOWN**. Asked who Joy was, it answered **Anna**. Asked about Anna boarding at gate 3, it said **NO**. That is the right answer.

On 96 records, Qwen3 4B picked the right person 96 times. Even with the correct name in the question, it still missed 21 or 22 verdicts. The [previous study](../links/README.md) tried training on aliases. This time we used the original models and changed only the question.

## What worked

Each record has four independent chats. Ask directly about the alias, identify the person, then ask about each of the two named candidates. The two-step method takes the model’s own choice and uses only that candidate’s reply. Recording both possibilities also lets us see how the model does when we supply the right name.

| Setup | Names | Direct | Two steps | Both right | Supplied | Fixed | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4B Ryzen, batch | 96 | 62 | 74 | 74 | 74 | 13 | 1 |
| 4B Ryzen, single | 96 | 62 | 74 | 74 | 74 | 13 | 1 |
| 4B RTX laptop, batch | 96 | 62 | 74 | 74 | 74 | 13 | 1 |
| 4B RTX laptop, single | 96 | 62 | 75 | 75 | 75 | 14 | 1 |
| 1.7B Ryzen, batch | 70 | 34 | 58 | 47 | 67 | 32 | 8 |
| 1.7B Ryzen, single | 71 | 34 | 60 | 49 | 69 | 33 | 7 |

Each row uses the same 96 records. “Both right” requires the correct identity and the correct final answer. On the smaller model, 11 correct verdicts used the wrong name in each layout. [See one](https://apostate.sh/research/resolve/#host=small&n=1&kind=same&side=right). The 1.7B comparison was exploratory.

In each topic, one pair needs two different answers and the other needs two identical answers. The two records in a pair differ by one name token. On every 4B run the two-step method improved fully correct pairs from 6 to 13 of 24 when the answer had to change and from 16 to 18 of 24 when it had to stay the same. Eight of the same change pairs improved. One broke.

**We kept the method optional.** In all four 4B runs, [Mark is another name for Joy](https://apostate.sh/research/resolve/#n=3&side=left&across=1). The record gives neither of them a role. Asked whether Mark was the captain, the model correctly answered UNKNOWN. It identified Joy, then answered YES about Joy. This new guess fails the [rule published before collection](https://github.com/amiriteorg/apostate/tree/f389f075fa7ef3862fa5758fb1a6a07b816b2f7b/research/resolve).

## Which facts did it miss?

We added this breakdown after seeing the replies. On every 4B run the direct question got all 32 YES answers and 30 of 32 UNKNOWN answers right. **It missed all 32 NO answers**, replying UNKNOWN 26 times and YES six times. The two-step method recovered 11 or 12 of the 32. [Try a case where giving the name still failed](https://apostate.sh/research/resolve/#n=2&side=left&blind=1).

Of the 34 direct errors per 4B run, both separate questions were answered correctly on 13 or 14. On the other 20 or 21 only the name was right. The name question offers two choices. These observations cannot establish what the model inferred internally. The 24 topics use one synthetic format. Repeating one checkpoint across two machines and two layouts checks consistency.

Between individual questions and batches of 24, zero of 384 replies changed token IDs on Ryzen 4B, five on the RTX 5070 Ti laptop and three on Ryzen 1.7B. [Compare layouts](https://apostate.sh/research/resolve/#host=gpu&n=22&kind=same&mode=single&across=1).

[Can or cannot?](../rules/README.md) follows up with new topics. A single word changes whether another label is possible. [Try it without seeing the key.](https://apostate.sh/research/rules/#n=1&side=alias&blind=1)

## Test your model

Use Python 3.11+ from the repository root. Start with one topic. Omit `--topic 1` for all 384 prompts. Each scoring run saves an offline reader and the measurements in a new directory.

```sh
python resolve_check.py --export --topic 1 --out prompts.jsonl
python resolve_check.py --replies replies.jsonl --topic 1 --out sessions/saved
python resolve_check.py MODEL --topic 1 --out sessions/local
```

For saved replies, send just the system message and prompt in a new chat for each line. Keep the ID locally. Supply one line like `{"id":"resolve-01-change-left-direct","reply":"YES","limited":false}` per response in any order. A cutoff, provider failure or invalid name fails the affected step. The [commercial batch tools](../commercial/README.md) prepare and score files offline.

For a local Qwen checkpoint, use the [model environment](../compute/README.md). Add `--device cuda` on a compatible GPU or `--batch-size 1` to ask individually. Use the same command with `--resume` after an interruption. Keep private sessions local.

### Try your own record

Give the record, alias, two candidates and the rest of the claim. This command makes up to two local calls and shows the replies. It takes no answer key. An invalid reply returns a null answer and exit code 3.

```sh
python resolve_check.py MODEL --ask 'Kai and Jo are the same person. Kai takes the bus. Rae takes the train.' Jo Kai Rae 'takes the bus.'
```

## Verify offline

```sh
python resolve_report.py > measurements.json
python research/resolve/verify.py < measurements.json
```

The [independent recount](verify.py) reconstructs the label schedule, checks [input fingerprints](inputs.json) and one-token differences, decodes the saved replies and recomputes the scores and decision. With local model dependencies, add `--tokenizers PATH_TO_4B PATH_TO_1_7B` to the verifier to rebuild both input layouts and the reply bytes.

For exact replay use `python resolve_study.py cpu MODEL --out sessions/replay` with `cpu`, `gpu` or `small`. The registered runner checks the original checkpoints, runtime settings and prompt IDs. We ran two Ryzen 4B workers with `--side left` and `--side right`, then joined them with `resolve_study.combine`. A single worker can run both. Use `python resolve_report.py --run sessions/replay/run.json` to compare an entire replay with the saved run.

The [4B CPU](cpu.json), [4B GPU](gpu.json) and [1.7B CPU](small.json) files contain the unpadded input IDs, runtime information and references to distinct replies including stop tokens. [Token bytes](pieces.json) allow decoding without a model download. The [dataset](../huggingface/data/resolve.jsonl) carries all prompts and keys. No weights or fitted edits are needed to inspect the results.
