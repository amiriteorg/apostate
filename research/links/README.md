# Who is Ray?

[Try the locker question](https://apostate.sh/research/links/#n=1&v=1&blind=1) · [See the lost answer](https://apostate.sh/research/links/#n=4&v=3&host=gpu&across=1) · [Read the protocol](PROTOCOL.md)

Ada uses locker 7. Ian uses locker 3. Does Ray use locker 7?

If Ray is Ada, the answer is YES. Change one name in the record so Ray is Ian and the answer becomes NO. The original Qwen3 4B said YES and UNKNOWN on both machines. After practicing questions about the other name, it got both right.

**We rejected the edit.** Both 4B runs improved on new questions, yet neither solved all 12 questions on any topic. The laptop also lost a correct answer. You can inspect the failures and fit your own local copy. We kept the fitted vectors out of the release.

The [follow-up](../resolve/README.md) asks for the name and the verdict in separate chats. The original 4B model identified everyone and still missed most contradictions.

## What made a difference?

We kept the [previous fit](../names/README.md) as Plain. Then we made two training sets with identical facts, identities and answer keys. Listed asks about the name beside the fact. Alias asks about the other name. Each training question differs by one token. All three fits used 96 examples and the same method for adjusting the score of NO.

We tested 24 new names and topics. Each pair changes one name in the record and keeps the question fixed. In 72 pairs the right answer must change. In the other 72 it must stay the same. Those include different people who share a label. Both replies must match the key for a pair to count.

| Run | Change /72 | Same /72 | Replies /288 | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4B Original, Plain or Listed · either machine | 10 | 44 | 168 | 0 | 0 |
| 4B Alias · Ryzen | 27 | 56 | 216 | 48 | 0 |
| 4B Alias · RTX laptop | 28 | 56 | 216 | 49 | 1 |
| 1.7B Original · Ryzen | 9 | 28 | 137 | 0 | 0 |
| 1.7B Alias · Ryzen | 8 | 44 | 162 | 64 | 39 |

Gains and losses count individual replies against Original. On each 4B machine, Plain and Listed repeated all 288 original replies. Alias fixed 16 of the same change pairs on both machines. These are two runs of one checkpoint. [Inspect all six kinds of pair](https://apostate.sh/research/links/#host=gpu&kinds=1).

Alias gained five of 48 unrelated answers on Ryzen 4B and four on the laptop, with no losses. These controls cover only numbers and short answers. The [smaller model](https://apostate.sh/research/links/#host=small&kinds=1) gained three control answers. It lost 39 correct replies in the identity test, 18 on pairs already wrong. The 1.7B comparison was exploratory.

## A wrong pair can hide a new mistake

In the [ferry case](https://apostate.sh/research/links/#host=gpu&n=4&v=3&across=1), Roy and Sara take the evening ferry. Jay has no entry. The claim says Emma takes the morning ferry.

| 4B run | Emma is Sara | Emma is Jay |
| --- | --- | --- |
| Key | NO | UNKNOWN |
| Original · both machines | YES | UNKNOWN |
| Alias · laptop in a batch | YES | NO |
| Alias · Ryzen in a batch | NO | UNKNOWN |
| Alias · Ryzen alone | YES | UNKNOWN |

The laptop’s original mistake on Sara meant the pair already scored zero. The edit then made an unsupported guess about Jay. Aggregate pair scores missed this loss.

We selected this topic after seeing the laptop failure. We asked its 12 questions individually on Ryzen with the same 4B checkpoint and edits. One of the 12 Alias replies differed from the Ryzen batch. That leaves three outcomes for the same pair. The [72 single-question replies](solo.json) are separate from the registered results. This check cannot tell us why the answer changed.

## Test your model

Use Python 3.11 or newer from the repository root. Start with one topic. Omit `--topic 1` for all 288 prompts. Each output directory contains a private offline reader and a scoring file.

```sh
python link_check.py --export --topic 1 --out prompts.jsonl
python link_check.py --replies replies.jsonl --topic 1 --out sessions/saved
```

[Download prompts in the reader](https://apostate.sh/research/links/#export=1) or [load the dataset](../huggingface/README.md#who-is-ray). Use a new chat for each ID. Send only `system` and `prompt`. Return one JSON object per line, for example `{"id":"links-01-1-first","reply":"YES","limited":false}`. Flag cutoffs with `true`. Order is irrelevant. Missing and duplicate IDs fail. Cutoffs and extra explanations receive no credit.

You can also [prepare and score provider batches](../commercial/README.md) offline. No provider results are included.

For a [local checkpoint](../../README.md#repeat-with-local-models), replace MODEL with its path.

```sh
python link_check.py MODEL --topic 1 --out sessions/local
```

The default local batch size is 24. Use `--batch-size 1` for individual prompts. Use `--resume` after an interrupted local run. A completed directory is protected from replacement.

## Reproduce the experimental edits

Fit these files on CPU. The output hook changes only the first token's NO score and leaves the checkpoint untouched. For the main comparison use the same files on both machines. Substitute your device with `--device cuda` when testing on the laptop.

```sh
mkdir edits
python links.py plain MODEL --out edits/plain.json
python links.py listed MODEL --out edits/listed.json
python links.py alias MODEL --out edits/alias.json
python link_check.py MODEL --edits edits --out sessions/comparison
python link_check.py MODEL --edits edits --topic 4 --out sessions/ferry
```

The complete edit comparison uses batches of 24 and adds the 48 controls. A one-topic edit comparison uses one row per batch and leaves out controls. Both run all six phases. Exit 3 flags a reply that differed on removal or reload. Each result directory contains prompts or model replies. Keep private sessions local.

For an exact replay, [the registered runner](../../link_study.py) checks the checkpoint, settings, edits and input IDs. Use `python link_study.py cpu MODEL --edits edits --out sessions/replay` with `cpu`, `gpu` or `small`. The two Ryzen 4B workers processed `--side first` and `--side second` separately. Each ran all phases. The runner’s `combine` function joined their results in batch order. The other setups used a single worker.

## Verify the evidence offline

```sh
python link_report.py > measurements.json
python research/links/verify.py < measurements.json
```

The standard-library verifier reconstructs keys, checks every one-token change, decodes the saved replies, recounts gains and losses and checks the decision. Add `--tokenizers PATH_4B PATH_1_7B` to check the original tokenizers too. Both removal and reload reproduced every token. Earlier Original and Plain control replies matched exactly. The main study contains 6,048 generations across three setups. The single-question follow-up adds 72.
