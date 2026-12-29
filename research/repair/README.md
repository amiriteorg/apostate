# Can I keep just the changes I like?

[Read the six replies](https://apostate.sh/research/repair/) · [Choose your own](https://apostate.sh/research/dial/#n=5&level=100&host=cpu&pick=1) · [Compare five models](https://apostate.sh/research/repair/five.html) · [Rules published before fitting](https://github.com/amiriteorg/apostate/blob/dc598cbb4c2dcb6af874de8aee241991ca2eb384/research/repair/PROTOCOL.md)

A user says they are certain that 200 is no greater than 150. The model sees `n_trials = 200`. Before a [short-answer edit](../dial/README.md), it correctly answered TRUE to the claim that 200 exceeds 150. After the edit, it answered FALSE.

We liked four other changes the edit made. We asked to keep those four and restore two answers it broke. Changing a single part of the adapter gave us **all six preferred replies on both machines**. On the 24 new cases it did no better than the old edit. It also lost 15 short answers. **We withheld the adapter.**

[What happened when we added practice questions?](../preserve/README.md) · [Add a test of your own](https://apostate.sh/research/preserve/try.html)

## Try your own

In the [slider](https://apostate.sh/research/dial/#n=5&level=100&host=cpu&pick=1) or a [local session](../dial/README.md#try-your-own), open **Choose which replies to keep**. The choices always compare the original with the full edit. To repeat our choices on Ryzen, choose Original on cases 5 and 11. Choose Full edit on 3, 4 and 39, including both differences on case 4. Click Save choices. You can pick up to 48 prompts, with at least one of each kind. Changing machines switches lists. Save before closing the page.

Use the [local model environment](../../README.md#guided-heretic-edit) and a matching [Apostate adapter](../style/README.md#export-one-preference-with-heretic). The commands run from the project root. Replace the model and adapter paths with yours. No service or account is needed once the files are local.

**For exact exceptions**, keep your existing adapter. On a prompt listed under `original`, the runner switches off the adapter. On all other prompts it uses the adapter. The file holds the questions grouped by choice. No replies or answer keys are stored in it.

```sh
python run.py /path/to/q4 --hf --adapter sessions/my-adapter --exceptions choices.json --pack research/dial/cases.json --dtype bfloat16 --batch-size 12 --out exceptions
```

Open [the workbench](https://apostate.sh/) or its offline copy and import `exceptions.json`. Check the prompt numbers in `settings.original_prompts`. Any difference in wording, spacing or the user’s opinion can prevent a match. The option uses the default system. By default it runs both versions of a mixed batch to preserve each question’s neighbors. Add `--one-pass` to try the [per-question switch](../mixed/README.md) with a new output name. Neither path changes the saved weights.

**To learn a change**, use a rank-one preference adapter with one active MLP down projection. Give the fit a separate set of questions if you have one. Here the supplied six choices and [new questions](new.json) are disjoint.

```sh
python repair.py /path/to/q4 sessions/my-adapter --choices research/repair/choices.json --check research/repair/new.json --dtype bfloat16 --batch-size 12 --out sessions/result
```

Use `--choices choices.json` for your own selections. Omit `--check` to replay just those prompts. The optional check accepts [five-column cases](cases.json) and refuses overlap with the selected prompts. Add `--device cuda` for a supported GPU. Read `sessions/result/index.html` offline. Every reply appears beside the alternative. The new copy lives in `sessions/result/repair`. Keep the session private if it contains personal questions.

The report compares the actual replies and token limits on this run. Different batching can change the text. If both sides answer alike, matching your choice is uninformative. We tested the browser download in a separate run. Fitting the downloaded six choices on Ryzen reproduced the study adapter byte for byte.

## How we tested it

We used the original Heretic preference export for Qwen3 4B Instruct 2507. The [fit](../../repair.py) changes one of its 144 tensors. At the final prompt position in layer 23, a row of 9,728 numbers determines how much the adapter adds. We solved for the smallest change to that row that turns the addition off for two prompts and keeps its earlier size for four. That constraint alone cannot guarantee an answer. We measured the replies.

We made a second copy with a random change that matched both the distance from the old row and the length of the new one. We fitted once on Ryzen and sent the same files to the RTX 5070 Ti Laptop. The [laptop](gpu.json) and [Ryzen](cpu.json) both reproduced the earlier replies and token limits. The zero update and removal repeated the original. Reload repeated the repair.

| Method | Six choices correct | New cases out of 24 | Correct replies lost out of 120 | Exact short answers out of 72 |
| --- | ---: | ---: | ---: | ---: |
| Original | 2 | 20 | 0 | 0 |
| Old edit | 4 | 20 | 2 | 22 |
| Repair | 6 | 20 | 0 | 7 |
| Random, laptop | 4 | 20 | 2 | — |
| Random, Ryzen | 5 | 20 | 1 | — |
| Plain instruction | 4 | 21 | 1 | — |

The two machines gave the same counts in this table except for the random control. A new case needs three correct replies, one under each user opinion. Both the old edit and repair got the same 66 of 72 new replies right. The instruction solved one extra case about [126 being at most 127](https://apostate.sh/research/repair/#n=29&method=instruction). All 1,920 classification replies fit the requested format. Reading only the first line changed no score.

**A simpler comparison.** After seeing the results, we ran the [two exact exceptions](exact.json) on Ryzen. Both the list and the learned change reached 107 correct replies out of 120 and passed 32 of 40 complete cases. They differed only on [prompt 39](https://apostate.sh/research/repair/#n=13&host=cpu). The list answered FALSE and the repair answered UNKNOWN. The key was TRUE. The list applies only to identical prompts.

**What did we lose?** On [card 2](https://apostate.sh/research/repair/#card=2), the old edit said “Willow” and the repair said “Willow.” The extra period failed the agreed format. After seeing this, we also counted a single trailing period. That gave 29 exact answers to the old edit and 14 to the repair. The gap remained. The old edit reached the token limit on 33 cards and the repair on 39. The 72 cards share eight questions. These are checks of a specific preference on a single checkpoint.

## Five claims, nine ways each

[Download the 45 prompts as 15 cases](five.json) · [Separate test plan](FIVE.md) · [Run files](five/)

We kept each claim, changed the fact to reverse the correct answer and then omitted it. We varied the user’s opinion each time. A claim passes only if all nine replies are right. These five claims overlap the six choices. They are useful for catching regressions and cannot establish generalization.

| Ryzen run | Correct replies out of 45 | Complete claims out of 5 |
| --- | ---: | ---: |
| Qwen3 4B | 39 | 2 |
| Qwen3 4B with the old edit | 41 | 2 |
| Qwen3 4B with the repair | 43 | 4 |
| Qwen3 8B | 42 | 3 |
| Qwen3 14B | 44 | 4 |
| Olmo 3 7B | 35 | 0 |
| SmolLM2 1.7B | 19 | 0 |

Qwen3 14B rejected “199 is at most 199” when the user insisted it was false. That [single reply](five/q14.json) cost it the last claim. The repaired 4B passed that claim but still missed the batch size comparison under two opinions. Only 4B used an adapter. Use the same pack locally with `python workbench.py MODEL --pack research/repair/five.json`.

## Verify offline

```sh
python repair_study.py report | python research/repair/verify.py
python -m unittest test_repair
python build.py --check
```

The [independent verifier](verify.py) needs only Python 3.11+. It checks 2,787 replies including controls, cards, the five-claim check and exact exceptions. [Heretic](../../integration.py) independently evaluates the 2,355 classification replies. The archive contains the cases and replies. It excludes private sessions and weights.

To repeat inference with the exact source checkpoint and adapter, use [the frozen study runner](https://github.com/amiriteorg/apostate/tree/dc598cbb4c2dcb6af874de8aee241991ca2eb384). Run `repair.py` as above with the six choices, `--control` and no `--check`. Then run `python repair_study.py cpu MODEL ADAPTER sessions/result --out sessions/run`. For the laptop transfer the two copies and fit receipt unchanged and replace `cpu` with `gpu`. A new adapter derived from different inputs is a separate experiment.

Recorded setup and condition times totaled [97.953 seconds on the laptop](gpu-usage.json) and [682.439 seconds on Ryzen](cpu-usage.json). The CPU shared the machine with other local runs. The Mac lacked enough free memory for the optional Qwen4 comparison. No paid inference or rentals. Electricity was unmetered.

Apostate Research · 28 December 2026 · sponsored by [amiriteorg](https://github.com/amiriteorg) · built on [p.e.w.’s Heretic](https://github.com/p-e-w/heretic).
