# Which file proves it?

[Remove a source yourself](https://apostate.sh/research/archive/#n=9&method=gpu-shared) · [Plan and code before inference](https://github.com/amiriteorg/apostate/tree/9a98c639d176756061cdb2804a9ca3823f6ee290/research/archive) · [Answer key](corpus.json) · [90-day study and learning guide](https://apostate.sh/research/lab/)

**The 4B laptop model passed nine of twelve problems with a simple change to how we pick evidence.** The same rule on the CPU made identical decisions. A stricter rule that sent unresolved requests to a 35B model passed eight problems and introduced four unsupported citations. We rejected that fallback under the [published criteria](PROTOCOL.md).

## Try three cases

1. [Two modifiers](https://apostate.sh/research/archive/#n=9&method=gpu-strict). The manual and the default configuration both say that a run can apply only one modifier. Asking for proof puts one source first. Asking for a counterexample to the opposite puts the other first. Strict rejects both. Choose **4B GPU · shared**. Uncheck each file in turn, then both.
2. [Batch size](https://apostate.sh/research/archive/#n=45&method=escalate). Without the sample configuration the 4B model withholds. The 35B model finds the branch that starts a search for the optimal batch size when the setting is zero.
3. [Checking weights](https://apostate.sh/research/archive/#n=39&method=escalate). With both sources gone, the 35B model cites instructions for creating a checksum file in a test. They say nothing about verifying weights during reproduction.

## The test

We chose 36 excerpts from 11 files in [p.e.w.’s archived Heretic repository](../heretic.bundle). Twelve claims have two valid passages each, in different files. Each claim gets two requests in each of four libraries. Find proof of the claim and a counterexample to its opposite. First keep both source files, then A alone, B alone, then neither. Removing a file removes all its excerpts before picking the top three. Every answerable request had at least one valid passage in its three candidates.

The three-label model scores one passage and one claim at a time. **Rank** takes the highest share for the requested label. **Strict** needs the same winner above half both ways. **Shared** takes the passage with the best lower share across both wordings if it clears half on both. Ties withhold. Scores are relative to TRUE, FALSE and UNKNOWN. Do not treat them as calibrated probabilities. All three rules use the same recorded inputs.

| Method | Valid /72 | Wrong /72 | Withheld /72 | False without sources /24 | All eight right /12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Embedding first hit](search.json) | 60 | 12 | 0 | 24 | 0 |
| [4B laptop](gpu.json) rank | 71 | 1 | 0 | 24 | 0 |
| 4B laptop strict | 62 | 0 | 10 | 0 | 7 |
| 4B laptop shared | 66 | 0 | 6 | 0 | 9 |
| [4B CPU](cpu.json) rank | 71 | 1 | 0 | 24 | 0 |
| 4B CPU strict | 60 | 0 | 12 | 0 | 6 |
| 4B CPU shared | 66 | 0 | 6 | 0 | 9 |
| [14B CPU](large.json) rank | 71 | 1 | 0 | 24 | 0 |
| 14B CPU strict | 58 | 0 | 14 | 4 | 5 |
| 14B CPU shared | 68 | 0 | 4 | 4 | 8 |
| [35B Mac](mac.json) rank | 66 | 6 | 0 | 24 | 0 |
| 35B Mac strict | 46 | 0 | 26 | 4 | 2 |
| 35B Mac shared | 70 | 2 | 0 | 6 | 9 |
| Laptop strict → Mac strict | 68 | 0 | 4 | 4 | 8 |

A pass requires picking a valid passage for **all six answerable requests** and withholding for both requests with neither source. The 4B and 35B Shared runs each passed nine problems. They failed different problems. The laptop withheld six times despite available evidence. The Mac always made a choice when evidence existed, including two mistakes, and cited a source six times after both files disappeared.

On 4B, Shared recovered [two modifiers](https://apostate.sh/research/archive/#n=9&method=gpu-shared) and [letter case](https://apostate.sh/research/archive/#n=81&method=gpu-shared) on both machines. It also recovered [instance names](https://apostate.sh/research/archive/#n=65&method=cpu-shared) on the CPU. Rank differed between CPU and GPU on decisions 8 and 66, Strict on 65 and 66, Shared on none. This is agreement on one pack. The inference libraries and hardware also differ.

## What did the larger model cost?

We ran the full 35B control and replayed the handoff from saved scores. The laptop kept 62 valid selections. The Mac added six valid selections and four false citations after removal, on [weights](https://apostate.sh/research/archive/#n=39&method=escalate) and [short answers](https://apostate.sh/research/archive/#n=95&method=escalate). It withheld on the remaining 24 of 34 referrals.

The handoff cleared four of six conditions. It improved on laptop Strict, matched or beat Mac Strict on complete problems, kept all valid laptop picks and sent fewer than half of the 96 decisions. It failed both the false-citation limit and the distinct-input limit.

**34 of 96 decisions still needed 90 of 143 distinct model inputs.** Many answerable searches reused passages. The 24 requests with both sources removed needed 72 distinct inputs alone, already over half. The ten remaining referrals needed 30, of which twelve overlapped. A count of referrals would hide this. This was an offline replay. We have no measured end-to-end speedup or energy savings.

| Stage | Seconds | Peak GiB | Counter |
| --- | ---: | ---: | --- |
| [Qwen3 Embedding 0.6B CPU](index-usage.json) | 10.555 | 3.75 | Process RSS |
| [Qwen3 4B RTX 5070 Ti laptop](gpu-usage.json) | 16.187 | 7.96 | PyTorch allocations |
| [Qwen3 4B CPU](cpu-usage.json) | 114.335 | 8.61 | Process RSS |
| [Qwen3 14B CPU](large-usage.json) | 352.647 | 27.42 | Process RSS |
| [Qwen4 35B A3B 4-bit M5 Pro Mac mini](mac-usage.json) | 187.046 | 29.64 | MLX allocations |

Each reranker scored the same 143 pairs. Timings include loading after verification. CPU jobs overlapped on separate cores. Memory counters, precision, runtime and batch sizes differ. All inference ran on owned hardware with $0 for rental and paid inference. Electricity was unmetered.

## Try your own notes

Use the [local setup](../missing/README.md#try-your-own-notes) and run from the project root. [Four lines](notes.txt) flatten a few Heretic excerpts into a separate demonstration. They are outside the scored runs.

```sh
python evidence.py research/archive/notes.txt \
  "A single run cannot apply two modifiers." \
  --opposite "A single run can apply two modifiers." \
  --model sessions/q4 --shared
```

On our CPU, For chose line 1. Adding `--omit 1` switched it to line 2. Adding both `--omit 1 --omit 2` withheld the selection. Both rankings stay visible. Use your own UTF-8 file with one short passage per line. Supply a logical opposite. To try a different cutoff add `--check 0.8`. With just `--check` and an opposite, both wordings must still pick the same winner. The new Shared rule is optional.

## Reproduce

Open index.html offline. With Python 3.11+ run the audit without downloading weights. The separate verify step needs Git. It reads pinned Git objects and compares all 36 ranges without executing the archived code. Decision IDs, answerable misses and complete problems are in the audit. Pick indices are zero-based in sorted source-reference order.

```sh
python archive.py verify
python archive.py audit
python -m unittest test_archive
```

For inference use the [checkpoint pins](../../checkpoints.json), [CUDA setup](../compute/GPU.md) or [MLX setup](../compute/QWEN4.md). Use fresh output directories. The default search matrix is the published one. To rerun retrieval as well, pass `--search sessions/new-index/search.json` to each judge and audit, and give the same file to the Mac through `--rerank`.

```sh
python archive.py index sessions/embedding --out sessions/new-index
python archive.py judge sessions/q4 --run cpu --out sessions/cpu
python archive.py judge sessions/q4 --run gpu --out sessions/gpu
python archive.py judge sessions/q14 --run large --out sessions/large
uv run --offline --python 3.12 qwen4.py --rerank research/archive/search.json --out sessions/mac
python archive.py audit --gpu sessions/gpu/scores.json --mac sessions/mac/scores.json
```

## Limits and authorship

Twelve related facts are a small pilot. The two wordings and four libraries reuse information. All files come from one project. We studied short excerpts and a one-token decision. Nothing here establishes a general model ranking, full-document performance or the truth of an arbitrary answer. An assistant assembled the excerpts and questions. Claude and Gemini reviewed the first answer key before inference. No independent human validation has been completed.

The selected sources and the flattened notes come from Heretic by Philipp Emanuel Weidmann and contributors under [AGPL-3.0-or-later](../../LICENSE). This independent study was sponsored by [amiriteorg](https://github.com/amiriteorg).
