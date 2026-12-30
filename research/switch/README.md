# Can a small edit help?

[Inspect the replies](https://apostate.sh/research/switch/) · [Get the 10,480-byte edit](readout.safetensors) · [Try your own names](#try-your-own-names) · [Verify the evidence](#verify-the-evidence)

We tried to teach Qwen3 4B Instruct 2507 to follow changes in a list. A small edit helped it tell which names belong together. It also made it accept wrong sums. **Keep the edit off by default.**

[Test it on unfamiliar records and choose which requests get the edit.](../scope/README.md)

## The question

Two people each go by two names. Each line names one person.

| First pairing | New partners |
|---|---|
| 1. Jones and Holland | 1. Jones and Hart |
| 2. Davis and Hart | 2. Davis and Holland |

Are Jones and Holland listed for the same person? The answer changes from yes to no. Reversing names within one line should leave the answer alone. So should reversing the options “yes or no.”

We used the [previous study](../pairs/README.md) for practice and held out [96 new names](cases.json). A complete question needs all eight versions right. The four questions for each group share names, so these are 24 groups. Both machines ran the same questions.

## The first edit

We fitted one vector on 768 practice prompts. It moves the first scores for yes and no in opposite directions. The original weights stay intact. The random control shuffles the coordinates of the same vector and matches the mean change on practice prompts. The line question asks about the same line instead of the same person.

| Pass | Laptop complete / 96 | Ryzen complete / 96 | Laptop correct / 768 | Ryzen correct / 768 |
|---|---:|---:|---:|---:|
| Original | 44 | 44 | 681 | 682 |
| Line | 89 | 90 | 760 | 761 |
| Random | 40 | 40 | 662 | 666 |
| Edit | 70 | 68 | 729 | 727 |
| Restored | 44 | 44 | 681 | 682 |

The edit gained 44 complete questions on the RTX 5070 Ti laptop and 42 on Ryzen. It lost 18 on each. Even the simpler wording lost four on each. Neither passed the [registered test](PROTOCOL.md).

### Why a capital letter mattered

[Open one changed answer](https://apostate.sh/research/switch/#host=cpu&view=case&id=switch-01-0-0-1-ny). On Ryzen, “yes” led “no” before and after the edit. But its score fell from 46.5 to 39.5. The untouched “Yes” at 40.25 won.

We checked every previously correct reply the edit broke.

* **Names.** On the laptop 37 of 38 losses were “yes” changing to “Yes.” On Ryzen it was 39 of 40. Both also changed [Knight and Berg](https://apostate.sh/research/switch/#host=gpu&view=other&id=switch-06-3-0-1-ny) from yes to no even though the names were still together.
* **Other tasks.** Each machine lost 19 arithmetic replies. Sixteen changed capitalization and three changed a correct no to yes. One previous error was fixed. No copying answer changed.

Ignoring capitalization gives 95 complete questions and 766 correct replies on each machine. We added that diagnostic after seeing the replies. Lowercase remains the primary rule.

## A second test on fresh names

We kept the vector. This time we raised only the score favored by the edit. In exact arithmetic both methods make the same change to the difference between yes and no. Raising just one prevents an unchanged third token from overtaking a score we lowered.

We [registered the follow-up](lift/PROTOCOL.md) after the laptop result and Ryzen preview, then tested six new groups. Each device saw the same 24 questions and [72 new checks](lift/prompts.jsonl).

| Pass | Laptop complete / 24 | Ryzen complete / 24 | Laptop checks / 72 | Ryzen checks / 72 |
|---|---:|---:|---:|---:|
| Original | 11 | 12 | 65 | 66 |
| Line | 20 | 19 | — | — |
| First edit | 14 | 15 | 50 | 49 |
| Raise only | 24 | 24 | 62 | 62 |
| Restored | 11 | 12 | 65 | 66 |

The revised edit eliminated 17 capitalized replies on the laptop and 16 on Ryzen. It answered all 192 name prompts correctly on each machine. Twelve newly complete questions were shared. **It passed the capitalization check and failed the broader test.**

Both machines accepted “70 plus 7 equals 78” with either option order. The revised edit lost five previously correct arithmetic replies on the laptop and six on Ryzen. It fixed two on each. All copy results held. The [reader](https://apostate.sh/research/switch/) lists the individual losses under “Follow-up on another 24 names.”

After removal, every original reply returned on both machines. We compared all 840 original sequences from the first study and 264 from the follow-up on each device. All 1,104 matched through the stop token on each.

These are small, related tests with one checkpoint and one familiar template. The same names ran on both machines. We cannot infer how the edit will behave on ordinary writing or other checkpoints.

## Try your own names

Use the [local model environment](../../README.md#guided-heretic-edit) and the pinned checkpoint. From the repository root, fetch it once if needed.

```sh
python checkpoints.py q4 --fetch sessions/base-q4
python switch_preview.py sessions/base-q4 --case Rae Sam Jo Kim --out preview.json
```

Ask about the first two names in all eight versions. The preview shows the first token for the original, random, first edit and revised edit in one batch. The output file includes the prompts, keys and token scores. Nothing gets written into the checkpoint.

The preview keeps both answer scores and the strongest competitor. [On Ryzen](preview.json) it matched all 2,520 first tokens across the original, random and first edit on 840 prompts. Use full generation to check later tokens and stopping. We did not include the revised edit in that preview comparison.

## Verify the evidence

These checks run offline with Python 3.11 or later and no model. The first verifier reads the [export](../huggingface/data/switch.jsonl) independently, decodes saved token IDs, compares [raw file hashes](raw.json) and checks the decisions. The second reads the separate follow-up prompts and outputs.

```sh
python switch_report.py > scores.json
python research/switch/verify.py < scores.json
python research/switch/lift/verify.py > followup.json
```

Add `--restore sessions/recovered` to the first verifier to reconstruct both original run files. Add `--tokenizer sessions/base-q4` in the model environment to recheck the checkpoint, prompts and replies for both studies.

### Repeat with the model

```sh
python switch.py fit sessions/base-q4 --out sessions/refit
python switch.py test sessions/base-q4 --out sessions/test
python switch_report.py --run sessions/test/run.json
python switch_lift.py sessions/base-q4 --out sessions/lift
```

Fitting is optional and uses Ryzen in the study. It writes a new file for comparison with the [frozen digest](fit.json). Both test commands always use the published file. Add `--device cuda` for the laptop or `--resume` after an interrupted test. The primary Ryzen run resumed from 59 verified batches. All tests generate fresh replies after removing the edit.

[Study registration](https://github.com/amiriteorg/apostate/commit/f6782575a05ad4bd9b5aa824bbba5864e4d114b2) · [Frozen readout](https://github.com/amiriteorg/apostate/commit/ba62c879a3e758875dc3afcb2485267186b8d71d) · [Separate follow-up](https://github.com/amiriteorg/apostate/commit/64ebfa4ca44012c84e8350d145e8b71375b97bfe)
