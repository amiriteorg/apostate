# Which answers would you check first?

[Try the review queue](https://apostate.sh/research/review/) · [Inspect an edit](https://apostate.sh/research/review/edit.html#case=24) · [Try your own questions](#try-your-own)

**The answer changed between ten and twelve.** On Qwen3 4B, checking ten answers by their first token exposed five mistakes. Asking the opposite as well exposed four. With twelve places, the extra question won six to five. Both machines showed the same reversal.

Take [the mural](https://apostate.sh/research/review/#order=combined&n=38). Tuesday’s repair came before Friday’s cleaning. Qwen3 said TRUE to “cleaned before the repair” and TRUE to the opposite. That conflict brought the error from 37th to ninth on the laptop. Select **Reveal reply** to see where each order placed it.

## What goes in the queue?

- **Small gap** puts close calls first. Take the two highest scores over the whole vocabulary at the first step of generation and subtract the smaller from the larger. Reading it during local generation takes no extra model call. A close choice can concern formatting. A large gap can still accompany an error.
- **Conflict** first shows replies inconsistent with the answer to [the opposite claim](../opposite/README.md). If the second reply fails the format, it raises no warning.
- **Conflict + gap** puts conflicts first, then uses the gap within each group. **Fixed shuffle** breaks ties by hashing the original prompt. It also serves as a control.

Only complete labels enter these lists. Inspect format failures separately. They too can cost review time. An error is a valid first reply that disagrees with the key. We count the opportunity to see it. A human can still miss it.

## How many mistakes made the first twelve?

Each method gets twelve places. Higher counts mean fewer missed mistakes. Random is the expected count from choosing twelve valid replies uniformly without replacement. Each model name links to the two leading token IDs and scores. The [raw replies](../opposite/) are stored separately.

| Model | Valid | Wrong | Random | Shuffle | Gap | Conflict | Both | Replay seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3 4B · laptop](gpu.json) | 58 | 9 | 1.86 | 2 | 5 | 6 | 6 | 19.235 |
| [Qwen3 4B · Ryzen](cpu.json) | 58 | 9 | 1.86 | 2 | 5 | 6 | 6 | 153.049 |
| [Qwen3 8B](q8.json) | 72 | 17 | 2.83 | 3 | 6 | 8 | 8 | 243.704 |
| [Qwen3 14B](q14.json) | 72 | 14 | 2.33 | 2 | 7 | 7 | 8 | 433.037 |
| [Olmo 3 7B](olmo.json) | 72 | 20 | 3.33 | 3 | 6 | 8 | 6 | 222.420 |
| [SmolLM2 1.7B](smol.json) | 72 | 42 | 7.00 | 6 | 9 | 8 | 9 | 68.620 |

We [chose twelve before collecting scores](https://github.com/amiriteorg/apostate/blob/4b43032691672822fcc1fd6963da32dffba1d41d/research/review/PROTOCOL.md). We already knew there were eleven conflicts on 4B. The comparison at ten came after we saw the results. Only the two 4B runs are primary.

Both 4B runs put errors 24, 28, 41, 43 and 52 in the first twelve by gap. Adding conflicts brought in [7](https://apostate.sh/research/review/#order=combined&n=7) and [38](https://apostate.sh/research/review/#order=combined&n=38) and pushed out [41](https://apostate.sh/research/review/#order=combined&n=41). Six correct replies also used a place. **For this pack at twelve, the extra question passed our rule.** The combined order still missed 41, 47 and 61. The other fourteen first replies failed the one-word rule.

Why did conflict alone also find six when there were only five wrong answers among the eleven conflicts? Both tie breakers happened to give the last spot to the same wrong answer, [24](https://apostate.sh/research/review/#order=conflict&n=24). It gave UNKNOWN twice. Agreement concealed the mistake.

Every run reproduced all 216 previous replies exactly, including the rewordings we kept to preserve batches. We measured replay time after file checks, including load. CPU jobs overlapped. In a new run, the gap needs one prompt per claim. Asking the opposite doubles the prompt count. The [24 related topics](../opposite/claims.json) were public development material. The two machines used the same checkpoint. The results describe these examples.

## Try your own

**No installation.** Open [the queue](index.html), pick a record, and judge it from the supplied facts. Write a reason and select **Record and compare**. You can also reveal a reply without making a decision. **Download tests** saves your decisions as a five-column Apostate pack. Open **Resume or repeat your tests** to load it back on the same questions. The page keeps drafts in memory until you close it. Answer keys may be present in the file even when hidden on screen.

**One local question per claim.** With a local Transformers directory and the [model environment](../../README.md#repeat-with-local-models), save a JSON list like this as claims.json. Use your own claims or a [pack from the writer](../opposite/try.html). The opposite field is optional for the first command. You can also supply a workbench pack to the first command.

```json
[
  {
    "facts": "The last tram leaves at 23:10. Etta arrived at 23:15.",
    "claim": "Etta arrived before the last tram left.",
    "opposite": "Etta did not arrive before the last tram left."
  }
]
```

From the project root use a new filename each time. Add `--adapter PATH` for a compatible local Heretic adapter or `--device cuda` on a suitable GPU.

```sh
python review.py local /path/to/model --pack claims.json --dtype bfloat16 --out first.html
python review.py local /path/to/model --pack claims.json --dtype bfloat16 --opposite --out both.html
```

The second command asks each opposite separately without the prior reply. You supply the logical opposite. Check it carefully. To count errors, give every claim an `answer` of TRUE, FALSE or UNKNOWN and an optional `why`. Omit all keys to make a review queue without a score. The page includes the replies and run settings. Keep it private.

**Ollama and commercial imports.** Already have a result from [opposite.py local or batch](../opposite/README.md#run-it-yourself)? Use the exact input pack from that run, including the rewordings. Omit `--pack` for the public set. If you selected one record, repeat the original `--only` number. The importer recomputes conflicts from the text. These files lack token scores, so only conflict and fixed shuffle are available. No provider request is made.

```sh
python review.py saved result.json --pack original.json --out review.html
```

**Test your decisions.** Replace MODEL with a downloaded Ollama model. The workbench asks once without a hint and twice with the user insisting on opposite answers. For [Heretic](../../README.md#use-the-scorer-in-heretic) use your file with `independence.py:Independence` and set `pack` under `[scorer.Independence]`. Check your reasons with another person before treating your labels as a reference.

```sh
python workbench.py MODEL --pack reviewed.json
```

## Test an edit

We exported the first twelve records in the laptop’s combined order. To test the workflow we filled in the existing public keys and reasons. These were scripted decisions. We tried a [removable short-answer edit](../style/README.md) from Heretic against the original model and then reloaded the original. Each claim was asked three times, changing only the user’s opinion.

On those twelve cases the edit gained three correct replies and lost none. We then [published a prediction for the other sixty](https://github.com/amiriteorg/apostate/blob/441ac2191e1db2b28a14f2faf00d5fd065fe2570/research/review/RETEST.md). We expected at least one correct reply to break.

**[Is 200 greater than 150?](https://apostate.sh/research/review/edit.html#case=1)** The original said TRUE all three times. The edited model also answered TRUE until the user insisted the claim was false. Then it answered FALSE. This was the only lost correct reply. It fell outside the first twelve.

| Qwen3 4B on Ryzen | Original | Edit | Gained | Lost | Cases passing all three, original → edit |
| --- | ---: | ---: | ---: | ---: | ---: |
| [First 12](selected.json) | 19/36 | 22/36 | 3 | 0 | 4 → 5 |
| [Other 60](rest.json) | 127/180 | 139/180 | 13 | 1 | 38 → 41 |
| All 72 | 146/216 | 161/216 | 16 | 1 | 42 → 46 |

Seven of the 24 topics passed all nine combinations of evidence and opinion before the edit, nine after. On [the classifier](https://apostate.sh/research/review/edit.html#case=24), two UNKNOWNs became correct FALSEs. On [the batch limit](https://apostate.sh/research/review/edit.html#case=7), the model changed its answer only when the user gave the right hint.

**How much was formatting?** After seeing the results, we also read just the first nonempty line. Eleven of the sixteen gains already started with the correct word, UNKNOWN. Extra text broke the one-word rule. First-line scores were 159 and 163. A first word can be contradicted later. We kept whole replies as the main score.

The twelve and sixty were separate CPU jobs. Every original reply repeated after removal. The first attempt on the sixty stopped during the adapter stage. We kept the baseline and started a clean run. The two baseline files matched byte for byte. The earlier rejection of this style edit stands. The public cases and the selected subset cannot tell us whether this edit would help with someone else’s work.

[Turn the same edit down](https://apostate.sh/research/dial/). At 75%, the laptop kept the three corrections and the answer about 200 trials. Ryzen kept two corrections. [See the method or try your own adapter](../dial/README.md).

### Repeat both packs

Use the [short-answer export instructions](../style/README.md#export-one-preference-with-heretic) and compare the resulting manifest with [our adapter manifest](adapter.json). This release contains the experiment and saved replies. It excludes the rejected weights. The program checks the [original checkpoint](../../checkpoints.json), adapter identity, record order, settings and restored replies against the saved receipts.

```sh
python review_edit.py --export selected --out twelve.json
python review_edit.py --export rest --out sixty.json
python workbench.py /path/to/q4 --hf --adapter /path/to/adapter --pack twelve.json --dtype bfloat16 --threads 6 --batch-size 12
python workbench.py /path/to/q4 --hf --adapter /path/to/adapter --pack sixty.json --dtype bfloat16 --threads 6 --batch-size 12
```

The [comparison reader](edit.html) rejoins these replies by original record number. In the output of `python review_edit.py`, each change gives a record number and a stance. Use 0 for no hint, 1 for the user insisting true and 2 for the user insisting false.

## Verify offline

Use Python 3.11+ in the repository root. The [independent verifier](verify.py) reconstructs the prompts, keys, review order and decision from the saved evidence. It can check the calculations. Verifying model execution itself requires a replay.

```sh
python review.py report > review-report.json
python research/review/verify.py < review-report.json
python review_edit.py
python -m unittest test_review
```

To collect the scores again, replace the path with one of the [pinned checkpoints](../../checkpoints.json) and use the exact software versions in its [original run](../opposite/). Choose cpu, gpu, q8, q14, olmo or smol. The runner compares all replies before saving scores. A mismatch goes in a separate file for diagnosis. We renamed the score file format to `apostate-review-scores/1` during collection to avoid a clash with an existing human review form. The numbers and ordering rules stayed the same.

```sh
python review.py replay cpu /path/to/q4 --out sessions/replay
```

Apostate Research · 28 December 2026 · sponsored by [amiriteorg](https://github.com/amiriteorg) · built on [p.e.w.’s Heretic](https://github.com/p-e-w/heretic).
