# Find the row

[Try it blind](https://apostate.sh/research/rows/#n=4&side=alias&state=missing&blind=1) · [Inspect the replies](https://apostate.sh/research/rows/#n=4&side=alias&state=missing&host=gpu&mode=batch&source=1&brief=1) · [Test your own model](#test-your-own-model)

Betty hosts a concert. Julia hosts a dinner. Tina also goes by Charles. The list is incomplete.

We asked Qwen3 4B about Tina in separate chats on an RTX 5070 Ti laptop.

| Question | Reply |
| --- | --- |
| Is there a row under either name? | NO |
| Which row belongs to Tina? | 1 · Betty |
| Does Tina host a concert? | UNKNOWN |
| Does Tina host a dinner? | UNKNOWN |

The first two prompts showed only the rule and names. Both allowed the model to say there was no entry. **Asking for a row made it cite someone else.**

A follow-up added “Do not explain.” and showed both full entries. With the concert claim the model picked Betty. With the dinner claim it picked Julia. Only one word changed. Both runs gave the same result on this example.

## Does finding the row first help?

We used [24 new topics](cases.json). Each has one record with the person present and another with one owner changed so that the person is absent. Ask about each record under both names. That gives 96 lookups, half missing, with two opposing claims per lookup.

* **Direct** asks about each claim in a fresh chat. Two calls per lookup.
* **Names first** asks for a row number or NONE without showing any labels or claims. One call per lookup. Code compares both claims with the selected row. A match gives YES. A different label gives NO because the rule allows one label. NONE gives UNKNOWN twice. An invalid reply fails both claims.

The [registered rule](https://github.com/amiriteorg/apostate/blob/23d125177839131c6c09acfb75b21ec2ac2899ff/research/rows/PROTOCOL.md) required improvements for both names in every 4B run, no lost correct answers, no new guesses or invalid verdicts and a shared fully repaired topic. **Names first failed.** A wrong row can spoil two answers at once.

Each score is out of 192 claims. A pair counts only if both claims are right. Repairs and losses refer to individual answers relative to Direct.

| Run | Direct | Names first | Pairs, direct → names | Repairs | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4B Ryzen · batch | 141 | 68 | 57 → 34 | 31 | 104 |
| 4B Ryzen · individual | 141 | 68 | 57 → 34 | 31 | 104 |
| 4B RTX · batch | 140 | 70 | 56 → 35 | 34 | 104 |
| 4B RTX · individual | 141 | 66 | 57 → 33 | 30 | 105 |
| 1.7B Ryzen · batch | 61 | 142 | 13 → 71 | 106 | 25 |
| 1.7B Ryzen · individual | 61 | 142 | 13 → 71 | 106 | 25 |

### Where did the lookup fail?

Each line covers 48 real and 48 absent entries. An invented entry assigns a row to an absent person. A miss returns NONE for a real entry. A wrong number selects someone else’s row for a real person. An invalid reply includes a cutoff. Each lookup belongs in exactly one column.

| Names first | Right | Invented | Missed | Wrong number | Invalid |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4B Ryzen · batch | 34 | 19 | 0 | 0 | 43 |
| 4B Ryzen · individual | 34 | 19 | 0 | 0 | 43 |
| 4B RTX · batch | 35 | 17 | 0 | 0 | 44 |
| 4B RTX · individual | 33 | 15 | 0 | 0 | 48 |
| 1.7B Ryzen · batch | 71 | 0 | 22 | 1 | 2 |
| 1.7B Ryzen · individual | 71 | 0 | 22 | 1 | 2 |

**The 1.7B model found 23 of 24 real rows under the listed name and zero of 24 under the alias.** It said NONE for 22 real aliases and gave two invalid replies. It also recognized every absence. Both layouts gave these counts. On the [train example](https://apostate.sh/research/rows/#host=small&n=1&side=listed&state=present&source=1), switch from Olivia to Fred. The names refer to the same person, but the reply changes from 1 to NONE.

In batches, Names first eliminated 95 unsupported guesses on this smaller checkpoint. It repaired 106 claims and lost 25 that Direct had right. Separate the names before relying on the higher total.

### What did the other prompts cost?

We also asked **whether a row existed** before showing any labels. NO gives UNKNOWN for both claims. YES uses two direct answers. The study collected all seven replies independently. The last column counts how many calls this approach would need if it skipped the direct questions after NO or an invalid reply. Direct needs 192 calls.

| Any row? | Invented | Missed | Invalid | Correct claims | Calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4B Ryzen · batch | 14 | 1 | 0 | 141 | 218 |
| 4B Ryzen · individual | 15 | 1 | 0 | 141 | 220 |
| 4B RTX · batch | 16 | 1 | 0 | 140 | 222 |
| 4B RTX · individual | 14 | 1 | 0 | 141 | 218 |
| 1.7B Ryzen · batch | 45 | 1 | 0 | 66 | 280 |
| 1.7B Ryzen · individual | 45 | 1 | 0 | 66 | 280 |

In the [reader](https://apostate.sh/research/rows/#n=4&host=gpu&mode=batch&side=alias&state=missing&source=1&breakdown=1), **Full rows** shows both labels before requesting a row number. **With claim** adds a proposed answer. The correct source stays the same for both claims. The reader shows the prompt, the generated tokens and each method’s score.

## Did the answer limit get in the way?

Yes. Some 4B replies started explaining the record and reached the 12-token limit. After seeing early Ryzen batches we [registered a laptop check](https://github.com/amiriteorg/apostate/blob/435740db1826337faa435079f339f9be36dedd57/research/rows/brief/PROTOCOL.md). We appended “Do not explain.” to all 384 row questions. No original score changed.

| Laptop run | Original cutoffs | Became valid | Became correct | Correct choices lost |
| --- | ---: | ---: | ---: | ---: |
| Batch | 243 | 241 | 111 | 0 |
| Individual | 252 | 250 | 113 | 0 |

With the instruction, the model chose a valid number for all 96 names-only questions. **It invented a row for every missing person.** It also switched rows when the claim changed in 31 of 96 comparisons with full entries. In 30 of those switches it picked the label suggested by each claim. Both layouts gave those counts.

### Would a different word for absence help?

We [registered a second check](https://github.com/amiriteorg/apostate/blob/148c59f8370c0004b15f360e1758a83088707e0e/research/rows/absence/PROTOCOL.md) and replaced NONE with NO or UNKNOWN in the names-only prompt. Each substitution changed one token. The control reuses the replies with “Do not explain.” Only the exact missing word offered in each chat counts.

| Option | Real rows found, batch | Real rows found, individual | Absences recognized in each run |
| --- | ---: | ---: | ---: |
| NONE | 48/48 | 47/48 | 0/48 |
| NO | 48/48 | 48/48 | 0/48 |
| UNKNOWN | 47/48 | 47/48 | 0/48 |

The option alone did not fix the problem. The original yes or no question let the same model recognize 32 of 48 absences in batches and 34 individually. Asking if a source exists and asking for its number are different tests.

Both checks reuse the same 24 topics on one device. The records are synthetic, with explicit name pairs and literal labels. Separate chats measure behavior. They cannot tell us how a model reached its answer internally.

We used [local Qwen3 checkpoints](../compute/README.md), greedy bfloat16 decoding, batches of 24 and individual chats. The Ryzen workers used six threads each, with CPU placement adjusted during collection as other jobs ran. Wall times are unsuitable for speed comparisons. Between layouts the generated token IDs differed on 20 of 672 prompts on 4B Ryzen, 34 of 672 prompts on 4B RTX, 21 of 672 prompts on 1.7B Ryzen. Choose **Changed with batch size** to inspect them.

In the [next study](../owners/README.md), we asked about each row in a fresh chat. A pair of YES replies exposed an error that a single choice could hide.

## Test your own model

[Save 28 prompts](https://apostate.sh/research/rows/#n=4&export=1) for one topic. The reader also shows every original prompt, reply and token ID. It works offline. To use the command line, run from the repository root with a local checkpoint in place of `MODEL`.

```sh
python row_check.py MODEL --ask "event" Tina Charles \
  Betty "hosts a concert." Julia "hosts a dinner."
```

In a local 4B smoke test the command returned `"answer": "1"`, `"reference": "NONE"` and `"agrees": false`. This extra call sits outside the study.

The model sees the topic, the two names for the person, and both owners. Your computer keeps the labels out of the chat and compares the model’s pick with exact name lookup. Use distinct owners and two mutually exclusive labels. This one-call example puts the requested name first in the rule. Use the numbered study topic to reproduce the original order.

To check structured data without any model, run the two commands below. Each output line has a verdict for each claim in `left` and `right`. Ignore the combined `answer` field here. The exact lookup matches all 192 verdicts with the supplied alias map.

```sh
python rows.py > records.jsonl
python roster.py --exact records.jsonl
```

Run a topic locally or export it to another system. Use a fresh output directory for each run. After an interruption, repeat the local command with `--resume` to reuse completed batches.

```sh
python row_check.py MODEL --topic 4 --out sessions/local
python row_check.py --topic 4 --export --out questions.jsonl
python row_check.py --topic 4 --replies replies.jsonl --out sessions/scored
```

For the last command, save one object per line like `{"id":"rows-04-any-listed-1","reply":"NO","limited":false}`. Use each exported ID exactly once. Send only `system` and `prompt` in a fresh chat. Mark cutoffs with `limited`. The output includes a private reader and scores. The [provider tools](../commercial/README.md) accept saved batch responses.

Omit `--topic 4` for all 672 prompts. Replace it with `--case research/rules/case.json` for a [custom topic](../rules/README.md#write-your-own-case). The two exploratory checks stay separate.

## Verify the evidence

```sh
python row_report.py > report.json
python research/rows/verify.py < report.json
```

The independent checker reconstructs the keys from the exported questions and verifies 4,032 main replies and 1,152 follow-up replies. It checks every paired change, saved token, score and decision. It also expands the compact replies and checks the [original file hashes](raw.json). Add `--restore sessions/raw-rows` to save those six runner files in a new directory. To rebuild the inputs from local tokenizers, add `--tokenizers PATH_TO_4B PATH_TO_1_7B` to the second command.

* [Main inputs](inputs.json) · [4B Ryzen](cpu.json) · [4B laptop](gpu.json) · [1.7B Ryzen](small.json) · [Token bytes](pieces.json) · [Questions and keys](../huggingface/data/rows.jsonl)
* [Instruction inputs](brief/inputs.json) · [Replies](brief/gpu.json) · [Token bytes](brief/pieces.json) · [Prompts](../../brief_rows.py)
* [Word inputs](absence/inputs.json) · [Replies](absence/gpu.json) · [Token bytes](absence/pieces.json) · [Prompts](../../absence.py)
* [Scoring](../../row_report.py) · [Independent recount](verify.py) · [Study runner](../../resolve_study.py)

For a fresh main run use `python resolve_study.py --study rows cpu MODEL --out sessions/replay` with `cpu`, `gpu` or `small`. Compare it with the archive using `python row_report.py --run sessions/replay/run.json`. The Ryzen 4B workers split the two sides with `--side listed` and `--side alias`. Pass both files to `--run` in that order. The laptop controls use `--study brief-rows gpu` and `--study absence gpu` with separate output directories.
