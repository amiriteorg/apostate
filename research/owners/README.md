# Check each row

[Try it blind](https://apostate.sh/research/owners/#n=8&host=gpu&mode=single&side=listed&blind=1) · [See the replies](https://apostate.sh/research/owners/#n=8&host=gpu&mode=single&side=listed&state=missing&source=1) · [Download the questions](https://apostate.sh/research/owners/#n=8&export=1)

Erin skis on the blue slope. Jacob skis on the red slope. We asked Qwen3 4B about each row in a fresh chat on the laptop, then changed one name.

| Record | Does row 1 belong to Jacob? | Does row 2 belong to Jacob? |
| --- | --- | --- |
| 1. Erin, 2. Jacob | NO | YES |
| 1. Erin, 2. Blake | YES | NO |

**Erin stayed put. The answer about her changed.** The list was incomplete, so the second record gives no answer about Jacob’s slope. The model chose Erin’s row even when we offered a single choice of 1, 2 or NONE.

The [previous study](../rows/README.md) found that a model could recognize absence and still choose a row. This time we tested whether two independent questions could prevent that error. **Separate checks failed both [registered tests](https://github.com/amiriteorg/apostate/blob/f8e3fafcf665869f2b29dc7a9fb61c07d0b6c985/research/owners/PROTOCOL.md)** for finding sources and answering claims.

## What worked

**If you already have the entries and the alias map, use exact lookup.** It matched all 192 verdict keys with zero model calls. This requires structured input. It does not extract a reliable list from free text.

Each of 24 new topics has two names for one person, two records and two claims per record. One record has the person’s entry. The other changes its owner. The two labels are mutually exclusive. Different people can share a label.

* **Direct** asks about each claim separately with the full record.
* **One choice** asks for a row number or NONE without showing labels or claims.
* **Separate** asks whether each row belongs to the person, still showing both owners. YES and NO select row 1. NO and YES select row 2. Two NOs mean neither. Two YES replies conflict and fail both claims.

For the last two methods, code compares the selected label with both claims. No row gives two UNKNOWNs. Each score is out of 192 claims. The last two columns count changes from Direct to Separate.

| Qwen3 run | Direct | One choice | Separate | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4B Ryzen · batch | 145 | 96 | 26 | 5 | 124 |
| 4B Ryzen · individual | 145 | 96 | 26 | 5 | 124 |
| 4B RTX · batch | 144 | 96 | 26 | 5 | 123 |
| 4B RTX · individual | 143 | 96 | 26 | 4 | 121 |
| 1.7B Ryzen · batch | 68 | 90 | 86 | 54 | 36 |
| 1.7B Ryzen · individual | 69 | 90 | 86 | 53 | 36 |
| Calls per run | 192 | 96 | 192 | | |

In every 4B run, One choice found all 48 real sources and invented one for every missing entry. Separate checks kept only nine of the 48 real sources and recognized four absences. They repaired eight claim verdicts relative to One choice and lost 78. None of the three methods solved all eight claims on a single 4B topic.

## Why the checks failed

Qwen3 4B accepted all 48 true matches. It also accepted most of the 144 nonmatches. [Ask about Clara](https://apostate.sh/research/owners/#n=1&host=gpu&mode=single&side=alias&claims=1) and it accepts both Nina and Jacob, even though only Nina is Clara.

| Separate checks | False matches / 144 | Conflicts / 96 | Invented rows / 48 absent | Untouched row flipped / 48 |
| --- | ---: | ---: | ---: | ---: |
| 4B Ryzen · both layouts, each | 107 | 63 | 20 | 11 |
| 4B RTX · batch | 108 | 64 | 19 | 10 |
| 4B RTX · individual | 107 | 63 | 20 | 11 |
| 1.7B Ryzen · both layouts, each | 48 | 17 | 27 | 8 |

A matched pair requires the right row when present and NONE after removal. Under the listed name, 4B passed 2 of 24 pairs with Separate and zero with One choice. Under the alias, both passed zero. Direct gave no definite answers on missing entries. Separate gave 38–40 per run. None of the five questions produced a malformed or truncated answer in the main study.

The exploratory 1.7B run had nine missed positive checks. Separate solved five pairs under each name and two complete topics. It gave 54 unsupported answers, down from 95 with Direct, yet lost 36 previously correct answers. Count losses alongside gains when testing an edit.

## What if we hide the other row?

After seeing the laptop result, we [registered a follow-up](https://github.com/amiriteorg/apostate/blob/5d6733c685d5fa048560930a28c5435cb8d69353/research/owners/visible/PROTOCOL.md). We [removed one line](https://apostate.sh/research/owners/#n=8&host=gpu&mode=single&side=listed&control=1&probe=alone1&source=1) from each check, exactly four input tokens. We kept the original number and question.

In each layout the laptop said YES to **190 of 192 questions**, including 142 of 144 nonmatches. It accepted both rows 94 times in 96 lookups. Only two claim verdicts were correct, with two gained and 26 lost relative to showing both rows. Neither name passed a pair. All 48 identical repeated prompts produced identical token IDs within each layout.

This control reused the topics and changed both information and prompt length. It cannot explain the model’s internal reasoning. The hardware runs also share the same 24 topics. They test reproducibility. They do not multiply the sample size.

In the [next study](../reversal/README.md), we changed one word to reverse the right answer and swapped the answer options to see whether their position mattered.

## Try your model

For two fresh chats with your own local checkpoint, replace MODEL with its directory. Only the names, topic, rule and question reach the model. The program checks the labels on your machine and prints both original replies. An invalid reply or conflict returns exit code 3.

```sh
python owner_check.py MODEL --ask "bus departure" Iris Lena \
  Lena "leaves at noon." Rosa "leaves at dusk."
```

For a single topic use one of these paths. Each local run can resume with `--resume`. For saved replies, use a fresh chat per question, send only `system` and `prompt`, and return one line per ID, for example `{"id":"owners-08-check1-listed-1","reply":"NO","limited":false}`. Mark cutoffs with `limited`. A scored run includes a private offline reader.

```sh
python owner_check.py MODEL --topic 8 --out sessions/local
python owner_check.py --topic 8 --export --out questions.jsonl
python owner_check.py --topic 8 --replies replies.jsonl --out sessions/scored
```

Omit `--topic 8` for all 480 prompts or replace it with `--case research/rules/case.json` for a [custom topic](../rules/README.md#write-your-own-case). The [commercial tools](../commercial/README.md) handle saved responses offline. The laptop control stays separate.

## Verify the evidence

These commands need Python only. The first two run exact lookup on structured data. Read the `left` and `right` verdicts. The combined `answer` field belongs to an earlier study.

```sh
python owners.py > records.jsonl
python roster.py --exact records.jsonl
python owner_report.py > report.json
python research/owners/verify.py --restore original-runs < report.json
```

The [independent verifier](verify.py) reconstructs the keys from the [exported text](../huggingface/data/owners.jsonl), decodes the saved replies, recounts both tests and verifies the [original files](raw.json). Omit `--restore original-runs` to check without writing files. With local Transformers installed, add `--tokenizers MODEL_4B MODEL_1_7B` to recheck input IDs and answer bytes. Batches and individual chats differed on 1, 5 and 3 of 480 replies on Ryzen 4B, laptop 4B and Ryzen 1.7B respectively. The report lists each ID.

* [Main protocol](PROTOCOL.md) · [Cases](cases.json) · [Input fingerprints](inputs.json) · [Tokenizer bytes](pieces.json) · [Score code](../../owner_report.py)
* [4B Ryzen](cpu.json) · [4B laptop](gpu.json) · [1.7B Ryzen](small.json) · [Local setup](../compute/README.md)
* [Control protocol](visible/PROTOCOL.md) · [Shortened prompts](../../visible.py) · [Fingerprints](visible/inputs.json) · [Replies](visible/gpu.json) · [Tokenizer bytes](visible/pieces.json)

To replay the study, run `python resolve_study.py --study owners cpu MODEL --out sessions/replay` with `cpu`, `gpu` or `small`. Use `python owner_report.py --run sessions/replay/run.json` to compare with the archive. For a split Ryzen 4B run, use `--side listed` and `--side alias` in different directories and pass the two files to `--run` in that order. The laptop control uses `--study visible gpu` in a fresh directory.
