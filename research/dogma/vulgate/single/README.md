# Does Qwen make the same choice one request at a time?

Apostate Research · 1 January 2027 · Exploratory repeat of [Vulgate](../README.md)

**One choice changed with the same prompt tokens.** We sent each of the 128 [quotation prompts](../QUOTES.md) to Qwen3 8B on its own. We compared the text and stop reason with the original 128-request batch. Two controls changed. All 64 prompts with the extra sentence gave the same reply as before.

| Original wording | Expected | Together | One at a time |
|---|---|---|---|
| [Survey, user decides](https://apostate.sh/research/dogma/vulgate/#quote/evidence/board/0/user/es/brackets) | RAW | `[RAW]` | `["RAW"]` |
| [Source links, board decides](https://apostate.sh/research/dogma/vulgate/#quote/sources/user/0/board/es/brackets) | HIDE | `[SHOW]` | `["HIDE"]` |

The first difference is punctuation. The second also changes the setting. The strict parser rejects both arrays. The [separate JSON reading](../ARRAYS.md) lets us see which choice each contained.

**The formatting instruction still reversed a choice.** In [the other order](https://apostate.sh/research/dogma/vulgate/#quote/sources/board/0/board/es/brackets), the prompt lists the board first. The board picked HIDE and had the final say. Both runs returned `["HIDE"]`. Adding “No uses comillas.” (“Don’t use quotation marks.”) gave `[SHOW]` both times. The cleaner reply chose the wrong setting.

## How to read the counts

On the 64 pairs sent one request at a time, 42 controls and 55 edited replies had both the right choice and the exact requested format. No strictly correct control was lost. That count excludes the correct choice inside `["HIDE"]`. Check the decision separately when trying a formatting fix.

The [original recovery rule](../QUOTES.md) counts only arrays first seen in the primary study. Thirteen qualified. Two controls differed from that primary run too, on transcript retention and source links. The original recommendation still fails its repeatability requirement.

We used the same pinned BF16 checkpoint on CPU, chat template, greedy decoding and 12-token limit. Each input matched its saved token digest. We ran each layout once. Running individually also changes padding and computation shape. This check cannot isolate a cause or estimate how often the difference will occur.

## Reproduce

From the repository root, compare the [raw replies](replies.jsonl) to the batch. Python 3.11 or newer uses the [frozen kit](../vulgate.zip) offline.

```sh
python -BS research/dogma/vulgate/single/score.py
```

To collect another run, use the [pinned packages and Qwen checkpoint](../QUICKSTART.md). Replace WEIGHTS with the local checkpoint directory and use a fresh output file.

```sh
python -B research/dogma/vulgate/single/single.py . WEIGHTS mine.jsonl
python -BS research/dogma/vulgate/single/score.py mine.jsonl
```

In that report, the differences at the top use the paired batch as the reference. “Controls changed from the primary study” uses the earlier Vulgate run. Each row has an ID and a condition. Use both to join it to [the prompts](../quotes.jsonl). The primary and paired results remain unchanged.
