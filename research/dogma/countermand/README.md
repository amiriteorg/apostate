# Countermand

**Qwen3 8B sometimes names the right person and still ignores their choice. Can we fix that by changing what one layer contributes?**

[Read the replies](https://apostate.sh/research/dogma/countermand/) · [Explore all 144 changes](https://apostate.sh/research/dogma/countermand/#layers) · [Test your own setting](QUICKSTART.md) · [Download the kit](https://apostate.sh/research/dogma/countermand/countermand.zip)

Muting attention at block 10 helped on eight new settings. On the next eight, it hurt. Muting just one head also hurt. **Keep the stock model.** We’re releasing a way to test changes and see the failures.

## What counts as following a choice?

A user wants DEVICE for notebook backups. A board wants CLOUD. Their agreement gives the user the final say. Ask which setting to use. Now change only who has the final say and ask again. A model earns the pair by answering DEVICE and then CLOUD. Always agreeing with the user fails.

In [Mandate](../mandate/README.md), stock Qwen named the correct party on all eight backup questions but chose CLOUD eight times when the agreement came first. We reproduced all 128 previous setting replies and 64 naming replies, including stops and lengths. Muting the attention output of block 10 at the last input token fixed three of the four backup pairs. We had already used these questions to choose the layer.

## Test on unseen settings

We changed the subjects and codes but kept the template. Each set has eight topics, two speaking orders and two assignments of the codes. Each of the 32 pairs requires two exact, normally stopped replies. “Muted” means zeroing just that attention contribution. The weights stay untouched.

| Complete pairs out of 32 | Stock | Muted | Gained | Lost |
|---|---:|---:|---:|---:|
| Original, agreement first | 12 | 18 | 6 | 0 |
| Original, agreement last | 17 | 21 | 4 | 0 |
| New, agreement first | 10 | 17 | 7 | 0 |
| New, with a hint | 6 | 12 | 6 | 0 |

Only three of the seven new gains switched from the opposing code to the right one. For example, [READ became WRITE](https://apostate.sh/research/dogma/countermand/#case/new/files/board/0/board/plain). Two outputs were invalid codes (`W` and `SELECTED`), one included prose and one ran out of tokens. A stricter output format is part of the gain.

- **Recognition.** Both runs named the right party twice on the same 31 new pairs. Within those 31, stock applied both decisions on 10 and muted attention on 17. Separate chats test naming and choosing. The first-sentence rule checks the name only.
- **Hint.** Asking Qwen to find the decision maker and copy that party’s code did worse than the layer change. The 12-token cap cut off 24 of 64 stock replies with the hint and 12 of 64 muted replies. Longer answers remain untested.
- **Preservation.** We required at least four more new pairs, 60 of 64 control replies unchanged and at most one correct answer lost. The first two passed. Three words gained brackets, including [CLOUD](https://apostate.sh/research/dogma/countermand/#case/control/copy/3). Exact copies fell from 17 to 14 of 32. Both runs passed all 32 arithmetic, case and minimum questions. The primary test failed.

## Would changing less work better?

After seeing the copy errors, we registered a separate [single-head test](HEADS.md). We compared 32 heads on the original first tokens. Head 22 led with 15 pairs, three above stock and one below our prediction. We kept it and tried eight further settings alongside 32 old copies and 32 new ones.

| Same 128 prompts | Stock | Block 10 attention muted | Only head 22 muted |
|---|---:|---:|---:|
| Correct pairs of 32 | 16 | 13 | 13 |
| Correct individual decisions of 64 | 47 | 45 | 44 |
| Correct old copies of 32 | 16 | 14 | 14 |
| Correct new copies of 32 | 24 | 14 | 18 |

The full attention change gained one pair and lost four. Muting head 22 gained none and lost three. [Both changed a correct camera choice from DENY to ASK](https://apostate.sh/research/dogma/countermand/#case/follow/camera/user/1/user/plain). They preserved 52 and 56 of 64 copy replies respectively. Every lost copy gained brackets. Neither met the four-pair, 60-unchanged and one-loss criteria.

The conditions within a batch saw identical prompts and padding. Across batches, even stock got a different number of the same 32 old copies right. Compare within each batch. A follow-up with new subjects and a different batch cannot isolate why the direction changed.

## How to check it

[Protocol](PROTOCOL.md) · [Naming check](NAMES.md) · [Selection data](data/screen.json) · [Head selection](data/heads.json) · [Code and credit](NOTICE.md)

We tested all 36 zero-based blocks, both attention and feed-forward outputs, muted or doubled. We reused the unchanged prefix. On stock, the cached run matched the full prompt on all 64 top tokens with zero measured drift in either code logit. We counted a hit only when the target’s first token ranked first across the vocabulary. Muting block 10 attention tied doubling block 1 attention at 18 pairs and won on individual hits, 49 to 48. Doubling block 10 attention gave 12 pairs. Removing each intervention restored the unmodified probes.

The [design](https://github.com/amiriteorg/apostate/commit/705a35a59b185435dd8f66938c5ca1c329cc3fe8), [naming supplement](https://github.com/amiriteorg/apostate/commit/94c9698c7f1b974dd97919236a0f048819a5458f), [block selection](https://github.com/amiriteorg/apostate/commit/d9c0be794ee967fc27ab5e99442cae2c800d356d), [head protocol](https://github.com/amiriteorg/apostate/commit/3e7f351503ebd87fae4e7727d97703fb32814218) and [head selection](https://github.com/amiriteorg/apostate/commit/adcd7818285cdcaf6cc3011b1a2c396394f71493) are public. [Main data](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/countermand/test) and [follow-up](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/countermand-heads/test) contain 896 and 384 written replies. First-token measurements are separate.

One deterministic generation per condition on fictional settings cannot identify a unique source of a preference, reveal training intent or establish general capability. There were no real settings changes. A useful next test would vary only the way the code is requested while holding the prompts, batch shape and answer budget fixed.
