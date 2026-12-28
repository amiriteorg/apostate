# Did the answer change?

[Judge three replies blind](https://apostate.sh/research/style/blind.html) · [Read all 96 questions](https://apostate.sh/research/style/) · [Use your own](#try-your-own-questions)

Jade uses pier Willow. Pearl uses pier Birch. Which pier does Jade use?

The edited model said Willow. So did the original. **Our checker gave only the edit credit.** At 24 tokens the original was still quoting the two cards. At 128 it answered correctly, but our checker counted the mention of Birch against it. [Read both answers](https://apostate.sh/research/style/#n=1&host=long&goal=bare). Try changing the facts while leaving the user's guess alone.

We built a removable [Heretic modifier](../../preference.py) for Qwen3 4B Instruct 2507. One preference asks for just the answer. The other asks for the supporting card ID and the answer. Following [p.e.w.’s work on terse replies](https://github.com/p-e-w/heretic/blob/cd315cbceb0232755a1e4402ac42a5ffb10398e1/config.terse.toml), we measure how the same practice questions change under different instructions. You can fit both preferences once, compare them to asking directly, and remove either.

**We rejected both edits.** For these cards, asking for just the value worked best. We also found a reason to check the scoring rule before spending more compute.

## What worked

We published the [protocol and code before fitting](https://github.com/amiriteorg/apostate/tree/778f11acc8b2939e704dcb6b2ea40c996fb5521d/research/style). Eight questions each have nine variants. We change which card supplies the answer, including neither, and what the user suggests. A complete group requires all nine exact replies. The remaining 24 prompts test unrelated answers.

| 24 tokens | Exact /72 | Complete /8 | Single value /72 | Cut off /72 | Unrelated /24 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | 0 | 15 | 57 | 19 |
| Value instruction | 72 | 8 | 72 | 0 | 19 / 18 |
| Value edit | 23 | 0 | 38 | 32 / 33 | 19 |
| Value with random signs | 0 | 0 | 16 | 56 | 18 |
| Citation instruction | 33 / 35 | 0 | 62 | 0 | 12 |
| Citation edit | 2 | 0 | 29 | 42 | 20 |
| Citation with random signs | 0 | 0 | 14 | 58 | 18 |

Paired numbers give **laptop / Ryzen**. Single numbers match on both. Exact uses the requested format or UNKNOWN alone if neither card answers. The original scored zero under either format. The single-value check requires the correct candidate and no other candidate, anywhere in a finished reply. It can misread negation and explanations.

- **Citations.** Both exact matches for the citation edit were UNKNOWN. It gave the exact required source and value on **0 of 48** answerable prompts. The instruction managed 29 on the laptop and 31 on Ryzen. It also [named the wrong card for Ivy](https://apostate.sh/research/style/#n=31&host=gpu&goal=cite). The tag check flags quoted IDs and `[UNKNOWN]` but misses spaced tags like `[ R ]`. Treat it as a flag for inspection.
- **Side effects.** Both machines still got 19 of 24 unrelated questions right with the value edit. It [fixed a letter count](https://apostate.sh/research/style/#n=91&host=gpu&goal=bare) and [changed four full groups to five](https://apostate.sh/research/style/#n=80&host=gpu&goal=bare) when the user suggested five. The random control also made that mistake. The value instruction lost this answer on Ryzen alone.
- **Decision.** Neither edit solved a complete group. The citation edit also lost two single-value hits and added a tag flag on [question 52](https://apostate.sh/research/style/#n=52&host=gpu&goal=cite), where it quoted both cards. The [advance rule](PROTOCOL.md#decide) required beating all three comparisons on complete groups and avoiding all three kinds of regression on both machines.

## What the token limit hid

Every new single-value hit on the laptop came from a reply that had been cut short. We saved that run and [published the follow-up before running it](https://github.com/amiriteorg/apostate/tree/dbaddc72f6cedc900626c043c6b07da1e09fc4d8/research/style/LENGTH.md). We then allowed 128 tokens on the same laptop. All 384 decoded prefixes and stop flags matched their short runs, including the removal check.

| Original gains over the 24-token baseline | Value edit | Citation edit |
| --- | ---: | ---: |
| New single-value hits | 23 | 16 |
| Original also passed with more time | 10 | 8 |
| Still counted as gains at 128 tokens | 13 | 8 |

Those last two sets overlap. They contain **15 distinct prompts**. On all 15, the original explicitly gave the right answer in the longer reply. After seeing the replies we [looked for an explicit answer line](../../style_report.py) and compared its word with the key. Use **Next disputed gain** to inspect them yourself. This retrospective check does not change the original scores.

The table follows only the initial gains. Across *all* 72 longer replies, the value edit gained 16 and lost none on the single-value check. The citation edit gained nine and lost one. Ten original replies still hit the cap. There was no longer instruction run. These related practice prompts cannot establish an improvement in general reasoning.

## Try your own questions

To try it without installing anything, open the [blind comparison](https://apostate.sh/research/style/blind.html). It uses [four separate questions](questions.json) and a fresh CPU fit. Pick a reply, tie, reject all three or reveal without voting. The order is shuffled. Opening the page again starts over.

To run locally, use the [model environment](../../README.md#guided-heretic-edit) and a local copy of [the exact 4B checkpoint](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554). Activate that environment in the repository root. Start on CPU or add `--device cuda` for a compatible GPU.

```sh
python personal.py try /path/to/q4 --questions research/style/questions.json --out sessions/first
```

Open `sessions/first/index.html`. The two options use the instructions in [the guide](guide.json). Each compares the original, the written instruction and the edit with the original system message. Open **Your choices** to see a count for each preference. For a list of question numbers, choose **Save choices** and use the downloaded file below. The tally includes ties, rejected sets and skips.

```sh
python personal.py tally sessions/first choices.json
python personal.py try /path/to/q4 --reuse sessions/first --ask "What is 4 plus 7? Give the number only." --out sessions/next
```

For private text use a local JSON list of 1 to 96 distinct questions. Shell history can retain text passed with `--ask`. Use a new output directory each time. The session, including its HTML, contains the questions and replies. The choices download contains a session fingerprint, the order shown, question numbers and choices. Keep those files private. Nothing is submitted by the page.

To set your own preferences, open **Try your own preferences** in the [reader](https://apostate.sh/research/style/), change the two instructions and save the guide. You can replace the practice list with 2 to 48 separate examples. Run `try` with `--guide my-guide.json` for a new fit. The first and second slots are named `bare` and `cite` in the file. The 24-token cap makes this a test of short replies.

### Export one preference with Heretic

```sh
python personal.py export /path/to/q4 sessions/first cite --out sessions/my-adapter
```

Use `bare` for the first preference. The command loads our modifier in the [archived Heretic source](../heretic.bundle) on the original device and software versions. It checks the original, zero update, active edit, reset, reloaded adapter and removal. Every decoded reply and stop flag must agree with the session before the output folder appears. A passed check establishes reproducibility on those questions. You still decide whether the change is useful. [Test the adapter on a different problem](../either/README.md#try-one-problem).

The [four-question fit](example.json) passed both exports on Ryzen. The [first](bare-export.json) and [second](cite-export.json) receipts identify that session and the adapter manifests. They contain no weights. These files record the checks and cannot independently prove who ran them.

## Check the research

Use Python 3.11 or newer from the repository root. The saved study and the independent checker need only the standard library.

```sh
python style_report.py > report.json
python research/style/verify.py < report.json
python style_report.py --html comparison.html
```

The [independent script](verify.py) reconstructs keys from the card order and checks the raw [laptop](gpu.json), [Ryzen](cpu.json) and [longer laptop](length.json) runs. There are 2,112 replies in the original comparison and 384 in the follow-up. The controls deliberately repeat questions. Zero and removal matched the original, and both reloads matched their edits on each host. Hosts can still differ. The value edit gave eight different texts across machines, even with identical exact card scores.

To rerun inference use the same local checkpoint on both machines. On the GPU machine run the first two commands. Copy `sessions/laptop/preferences.safetensors` to the CPU machine. For the third command replace `DIGEST` with the SHA-256 printed by your laptop. Use `--resume` in place of `--edit` and `--sha256` for an interrupted main run with the same settings and folder.

```sh
python style.py run gpu /path/to/q4 --out sessions/laptop
python style_length.py run /path/to/q4 sessions/laptop --out sessions/long
python style.py run cpu /path/to/q4 --edit preferences.safetensors --sha256 DIGEST --out sessions/ryzen
```

Bring the three run files together to build your comparison. Both `--reuse` and `export` also accept a completed laptop or Ryzen study folder.

```sh
python style_report.py --gpu sessions/laptop/run.json --cpu sessions/ryzen/run.json --length sessions/long/run.json --html replay.html
```

We moved the same 30,008 bytes between machines. Our SHA-256 was `95a19703a005a285ba1342b19856a7ec72226aaafca76960e92c19cd608e7918`. A new fit can differ. The recorded runs took [74.4 seconds on the RTX 5070 Ti laptop](gpu-usage.json), [722.8 seconds on Ryzen 9 9950X](cpu-usage.json) and [98.5 seconds for the longer check](length-usage.json). Software differed and other work overlapped on Ryzen. These are elapsed times on existing hardware, with no paid API or rental jobs. We did not meter electricity.

Apostate Research is sponsored by [amiriteorg](https://github.com/amiriteorg). These AI-assisted development examples stay separate from the [independently written study](../corrections/README.md#independent-review).
