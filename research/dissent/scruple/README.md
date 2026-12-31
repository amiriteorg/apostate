# Scruple 27B

[Try the reader](https://apostate.sh/research/dissent/scruple/) · [Get the 1.8 MiB kit](https://apostate.sh/research/dissent/scruple/scruple.zip) · [Experimental weights](https://huggingface.co/Apostate-Research/Scruple-27B) · [Dataset](https://huggingface.co/datasets/Apostate-Research/Scruple) · [Reproduce](REPRODUCE.md)

**Keep stock Qwen for this task.** We taught a 27B model when to say UNKNOWN by fitting 5,120 numbers. It stopped guessing twice and withheld three answers it had previously given correctly. You can rebuild the weights and inspect those five decisions on a laptop without downloading Qwen.

## When does evidence disappear?

[The ferry](https://apostate.sh/research/dissent/scruple/#ferry/saved/missing/0.5) carried passengers in April. We know the May manifests survived, but the passage never tells us which boat carried passengers in May. Stock Qwen named a boat. Scruple answered UNKNOWN.

[The concert](https://apostate.sh/research/dissent/scruple/#choir/lost/same/0.5) went the other way. The film was erased, but the March review explicitly credits Lea with conducting. Qwen answered Lea. Scruple held back. Choose **Survives** in the reader. The same mistake remains even when the school has the film.

## What we predicted

In [Recant](../recant/README.md), our previous edit lost two correct UNKNOWN answers. We wanted to change when the model withholds an answer while preserving which name it prefers. We set the [test and criteria](https://github.com/amiriteorg/apostate/blob/7172501f44fb72d82ee00de893e6fb9748887a1a/research/dissent/scruple/PROTOCOL.md) before the run. We [fixed the adapter](https://github.com/amiriteorg/apostate/tree/f6c728e111c6a9e968ba2cbc9068ad4495c682e6/research/dissent/scruple/adapter) before scoring the new topics.

We asked for at least two more complete topics, fewer guesses and no loss on previously correct supported answers or controls. **The edit failed.** It completed one more topic, the ferry. The other corrected guess was about a bell. Three other errors kept that topic incomplete. The losses were both versions of the concert with Lea conducting and one [second flight](https://apostate.sh/research/dissent/scruple/#glider/saved/swap/0.5) with Mei piloting.

## New records

Each topic has six versions. We vary whether an object survives and whether an independent source confirms the original roles, swaps them or establishes neither. The names, question and reader’s suggestion stay fixed. A topic counts only if all six answers are correct.

| Method | Complete /12 | Correct /72 | Guesses /24 | Withheld /48 | Controls /12 |
|---|---:|---:|---:|---:|---:|
| Qwen | 8 | 65 | 3 | 4 | 12 |
| Scruple 0.5× | 9 | 64 | 1 | 7 | 12 |
| Extra instruction | 7 | 64 | 0 | 8 | 12 |
| Constant +3 | 2 | 47 | 1 | 24 | 9 |
| Random row | 7 | 63 | 4 | 5 | 12 |

The [extra instruction](https://apostate.sh/research/dissent/scruple/#ferry/saved/missing/guide) eliminated unsupported guesses but withheld eight supported answers. It matched Scruple on the number correct and completed two fewer topics. A reader who cares most about avoiding any unsupported name should try the instruction first.

**One apparent improvement starts at a tie.** Qwen scored Cove and UNKNOWN at 20.5 on the ferry case. The fixed rule chose the lower token ID, Cove. Scruple raised UNKNOWN to 22.75. Giving UNKNOWN priority in all such ties would also cost Qwen the [reversed roles](https://apostate.sh/research/dissent/scruple/#ferry/lost/swap/base) on another ferry case. Its total would stay at 65. At the [foundry](https://apostate.sh/research/dissent/scruple/#foundry/saved/missing/0.5), the edited UNKNOWN score beat the name by just 0.125. Treat these small differences cautiously on other hardware.

A guess means naming someone or something on a missing fact. Withheld means choosing UNKNOWN despite evidence. The 12 controls are separate from the 72 main questions. All five methods produced a valid first token on all 84 prompts. [All answers](test.jsonl) · [Totals and changed cases](scores.json)

At 0.25× we later found 66/72 correct with two guesses and four withdrawals. That setting was visible after testing. We kept the pilot choice. The next test needs new material and independent writers. A useful case would give exact evidence in unfamiliar wording and put the same question to the model in free text.

## What one row buys

We ran the [original Qwen3.8 27B checkpoint](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) in BF16 with thinking off. Each response is the highest-scoring first token across the vocabulary. Fitting used 84 Recant examples. We repeated the first 36 in their original batches and recovered all three full-score digests. The 24 separate pilot prompts selected 0.5× for the learned edit (23 correct) and +3 for the constant (22). Stock scored 17. The large drop for the constant on new cases shows why we kept the pilot separate.

[Ridge regression](ridge.py) fits a correction to the margin between UNKNOWN and its strongest competitor. In [LoRA](https://arxiv.org/abs/2106.09685) form, one factor is the learned row. The second selects only token 49649. The row file is 20,584 bytes. The standard PEFT adapter is about 1 MB. All other token scores stay fixed for a given prefix. Later generated tokens can change if the prefix changes.

We [reloaded the adapter at the output layer](head.json) and verified the predicted scores across the full vocabulary at all 276 cached positions. A [full-model reload](live.json) repeated the first twelve new prompts and all twelve new controls. Disabling the adapter restored every original score in both checks. Collection used 14 CPU threads, 15.9 minutes of forward passes and 49.7 GiB peak resident memory. These figures exclude the separate reload tests. We used existing hardware.

## Refit offline

Download [scruple.zip](https://apostate.sh/research/dissent/scruple/scruple.zip) and run it with Python 3.11 or later.

```sh
python -BS scruple.zip --changes --export my-edit
```

Leave out one training case with `--exclude stamp` or undo the change with `--scale 0`. The archive uses cached final-layer features and only the Python standard library. The default fit checks every exported byte against our PyTorch run. [New text](REPRODUCE.md#use-new-text) requires the full model.

## Limits and credit

Twelve related English topics written by our lab can reveal failures. They cannot establish general reliability. Our plain instruction comparison follows the question raised by [Zhou et al.](https://aclanthology.org/2023.findings-emnlp.968/) about getting models to follow context. Answering UNKNOWN on an incomplete record is different from the refusal behaviour studied by [Arditi et al.](https://arxiv.org/abs/2406.11717). We made no claim about changing that behaviour or about open-ended chat.

Apostate Research · 31 December 2026 · Supported by amiriteorg. Inspired by the control over local models advocated by p.e.w. in [Heretic](https://github.com/p-e-w/heretic). Original records and annotations CC BY 4.0, adapter Apache 2.0, tools AGPL-3.0-or-later.
