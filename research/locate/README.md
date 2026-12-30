# Did it read the row?

[Open the reader](https://apostate.sh/research/locate/) · [Try three prompts](https://apostate.sh/research/locate/#try=1) · [Registered protocol](PROTOCOL.md) · [All 768 prompts](../huggingface/data/locate.jsonl)

Diana and Arnold are two names for one person. Row 1 says Diana. Row 2 says Olive. Does row 1 belong to someone other than Arnold?

On the laptop, Qwen3 answered **no**. We repeated the line `1. Diana` just before the question. It switched to **yes**. In separate chats it copied Diana correctly and said Diana and Arnold were the same person. [Inspect all five replies](https://apostate.sh/research/locate/#n=1&slot=0&word=another&order=ny&probe=target-0-another-ny).

On this run repeating the right line [fixed 17 answers](https://apostate.sh/research/locate/#n=1&slot=1&word=this&order=ny) and broke 17 others. Looking only at the total would hide every change.

## What went wrong?

We used 24 fresh lists with two numbered rows. One owner changes. We ask about both versions with two wordings and two answer orders. A complete list needs all eight answers right. Each test starts a new chat. The copy and comparison are independent checks of what the model can do in those prompts. They cannot establish how the model produced its verdict.

| Separate checks | Qwen3 laptop | Qwen3 Ryzen | SmolLM2 Ryzen |
|---|---:|---:|---:|
| Copied the correct name | 48/48 | 48/48 | 46/48 |
| Recognized two names for one person | 48/48 | 48/48 | 31/48 |
| Recognized two different people | 26/96 | 26/96 | 31/96 |
| Direct mistakes despite both checks passing | 23/66 | 22/67 | 45/101 |

The split by matching and different names is descriptive. Of the 96 different pairs, Qwen3 on the laptop answered yes 63 times, no 26 times and gave seven invalid replies. All seven were uppercase-initial Yes. Ignoring case leaves the count of correct comparisons unchanged. Always answering no would score 96/144 across the comparison set. The model got 74/144.

## Which changes helped?

Each cell gives **correct answers out of 192** followed by **complete lists out of 24**. The first three rows are actual model verdicts. The last three reuse replies and include software decisions.

| Method | Qwen3 laptop | Qwen3 Ryzen | SmolLM2 Ryzen |
|---|---:|---:|---:|
| Ask directly | 126 · 0 | 125 · 0 | 91 · 0 |
| Repeat target row | 126 · 0 | 123 · 0 | 96 · 0 |
| Repeat neighbor | 118 · 0 | 118 · 0 | 84 · 0 |
| Give correct name and compare | 116 · 2 | 116 · 2 | 92 · 0 |
| Copy then compare | 116 · 2 | 116 · 2 | 88 · 0 |
| Copy then apply the written rule | 192 · 24 | 192 · 24 | 188 · 23 |

**Only copying and applying the rule in code passed the registered Qwen3 test.** Neither asking the model to compare names nor repeating the relevant row passed. No candidate passed across both families. The Qwen3 runs used the same weights and lists. Eleven of 768 replies differed across devices.

For the comparison methods we collected answers for every possible owner in advance. We selected the relevant comparison in the requested order and flipped its meaning for “another”. A live second call with a different batch could produce a different answer. For the rule method we checked whether the copy matched either alias. We never passed the answer key to the method.

The rule reused 48 copy calls for 192 verdicts. For Qwen3 that meant 2,698 input tokens and 144 output tokens including stop tokens. The direct questions used 192 calls, 16,360 input tokens and 384 output tokens. These counts describe the saved replies each method needs. We actually ran all 768 prompts on each of three setups.

For lists already in this format, a program can read the row and apply the rule with **zero model calls**. The point of the experiment is to test where a model helps and where it introduces errors. We did not test extraction from messy documents.

## A right answer can hide a bad copy

* [The fog survey](https://apostate.sh/research/locate/#host=smol&n=22&slot=0&word=this&order=yn&probe=copy-0) asked for Perry. SmolLM2 copied Polly from the other row. Neither belonged to the person in question. The rule got four answers right from the wrong evidence.
* [The portrait session](https://apostate.sh/research/locate/#host=smol&n=11&slot=0&probe=copy-0) asked for Perry. SmolLM2 replied `3. Emily`. That name appeared nowhere in the list. The rule stopped for four questions, including two that previously had valid replies. Introducing invalid replies fails the registered decision.

Requiring the correct source as well as the correct verdict leaves 22 of 24 fully supported SmolLM2 lists. This extra check does not change the registered scoring rule.

## Run your own list

[Try three prompts by hand](index.html#try=1) or run all 32 for your own list with a compatible local chat model. The first two names refer to the same person. The third replaces the first. The fourth stays on the neighboring row.

```sh
python locate_check.py MODEL_FOLDER --case Catherine Kate Lewis Emil --row 2 --out sessions/example
```

Open `sessions/example/index.html` or read `scores.json`. Omit `--case` and `--row` to run the full set. Choose a new output directory. You can also [prepare commercial batches offline](../commercial/README.md) or use a saved file with one JSON object per line. Include the original `id`, a string `reply` and a boolean `limited` for cutoffs. The importer accepts shuffled rows and checks IDs.

```sh
python locate_check.py --export --out questions.jsonl
python locate_check.py --replies replies.jsonl --out sessions/answers
```

## Verify the evidence

We [registered the prompts, input token IDs, checkpoint hashes and decisions](https://github.com/amiriteorg/apostate/commit/43a8e54f7fcb7e25c887f3c51cdb3fe7f96e777e) before collecting replies. From the repository root, Python 3.11 or later can check the saved evidence offline.

```sh
python locate_report.py > scores.json
python research/locate/verify.py < scores.json
```

The [independent verifier](verify.py) reconstructs the keys from the question text, decodes every saved reply, recomputes the scores and verifies the [original run hashes](raw.json). Add `--restore sessions/recovered` to recover all three files in a new directory. Add `--tokenizers QWEN_FOLDER SMOL_FOLDER` in the [model environment](../../README.md#guided-heretic-edit) to recheck the checkpoint files and tokenization.

For fresh inference with a registered model, fetch its pinned files once, then run offline.

```sh
python checkpoints.py smol --fetch sessions/base-smol
python locate.py smol sessions/base-smol --out sessions/locate-smol
python locate_report.py --run sessions/locate-smol/run.json
```

For Qwen3 replace `smol` with `q4`. Add `--device cuda` to the study command for the laptop. For an interrupted study, run the same command with `--resume`.

The [next study](../pairs/README.md) keeps the question fixed. It changes which names go together and tests a harmless reversal of the same size.
