# Two questions

[Try the box example](https://apostate.sh/research/steps/#n=1&side=alias&state=match&host=gpu&mode=batch&follow=1) · [Test another model](https://apostate.sh/research/steps/#n=1&side=alias&state=match&host=gpu&mode=batch&compare=1) · [Check the study plan](https://github.com/amiriteorg/apostate/blob/6c23cb0ad7f5a5b53598a515c5b95bcdc34eb90c/research/steps/PROTOCOL.md)

Helen and Brian are the same person. The list says Helen ships a **small** box. We asked Qwen3 4B which box was on the list.

| Text alongside the list | Reported entry |
| --- | --- |
| Brian ships a small box. | Small |
| Brian ships a large box. | Large |
| Brian | Small |

The record never changed. Only the claim changed between the first two questions. **The model changed its report to agree with the new claim on 148 of 288 questions in batches and 147 individually.** This example comes from the exploratory laptop follow-up below.

## Can two questions fix a wrong verdict?

The [previous study](../rules/README.md) found that spelling out a rule did little to help Qwen3 4B recognize a contradiction. This time we used 24 new topics. For each judgment we asked three questions in separate chats with the same record and claim.

1. Does the evidence prove the claim, disprove it or leave it open?
2. Can one person have two different labels?
3. Which entry is listed for this person, under either name? Choose A, B or NONE.

We compared the first reply with a [decision table](../../steps.py) that sees only the last two replies and the letter for the claim. A matching entry gives YES. No entry gives UNKNOWN. A different label gives NO when the rule allows only one label, and UNKNOWN when it allows several. Either reply being invalid fails the decision.

[Change the example](https://apostate.sh/research/steps/#n=1&side=alias&state=other&host=gpu&mode=batch) so Helen ships a large box and the claim says Brian ships a small one. If a person cannot ship both, the direct answer was UNKNOWN. The model separately found the large box and said two labels were forbidden. Those replies correctly give NO. [Remove Helen’s entry](https://apostate.sh/research/steps/#n=1&side=alias&state=missing&host=gpu&mode=batch&fix=1) and the model still reports a large box. The two calls now turn a correct UNKNOWN into an unsupported NO.

## Results

Read each arrow from one direct reply to the decision from two replies. Listed and Alias require a correct NO under **cannot** and a correct UNKNOWN under **can**. Missing requires UNKNOWN twice.

| Model and device | Run | Correct /288 | Listed /24 | Alias /24 | Missing /48 | Fixed | Lost | New guesses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4B · Ryzen | 24 at once | 234 → 164 | 3 → 17 | 0 → 10 | 46 → 0 | 25 | 95 | 93 |
| 4B · Ryzen | One at a time | 234 → 164 | 3 → 17 | 0 → 10 | 46 → 0 | 25 | 95 | 93 |
| 4B · RTX 5070 Ti | 24 at once | 233 → 165 | 3 → 17 | 0 → 10 | 45 → 0 | 26 | 94 | 92 |
| 4B · RTX 5070 Ti | One at a time | 233 → 166 | 2 → 17 | 0 → 10 | 46 → 0 | 27 | 94 | 92 |
| 1.7B · Ryzen | 24 at once | 189 → 151 | 3 → 3 | 2 → 2 | 25 → 12 | 18 | 56 | 40 |
| 1.7B · Ryzen | One at a time | 190 → 150 | 3 → 3 | 3 → 2 | 25 → 12 | 18 | 58 | 42 |

**We kept the direct method.** The two calls improved the number of required changes on 4B, but lost correct answers and introduced unsupported guesses in every run. No 4B run got a missing pair right with the two calls. Our [decision rule](PROTOCOL.md#counting-and-decision) required preserving all correct direct answers. The weights and default behavior are unchanged.

## Which part failed?

Each of the first three counts is out of 288. The last four columns divide just the direct errors by what went wrong when we asked the two separate questions.

| Model and device | Run | Rule right | Entry right | Both right | Neither wrong | Rule wrong | Entry wrong | Both wrong |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4B · Ryzen | 24 at once | 286 | 150 | 150 | 25 | 0 | 29 | 0 |
| 4B · Ryzen | One at a time | 286 | 150 | 150 | 25 | 0 | 29 | 0 |
| 4B · RTX 5070 Ti | 24 at once | 286 | 151 | 151 | 26 | 0 | 29 | 0 |
| 4B · RTX 5070 Ti | One at a time | 286 | 151 | 151 | 27 | 0 | 28 | 0 |
| 1.7B · Ryzen | 24 at once | 256 | 138 | 124 | 12 | 2 | 72 | 13 |
| 1.7B · Ryzen | One at a time | 255 | 136 | 124 | 11 | 2 | 71 | 14 |

On the RTX laptop in batches, the direct answer was wrong 55 times. On 26 of these the model got both separate questions right. On the other 29 it missed just the entry. A correct verdict can hide a wrong reply too. This happened 14 times with the two calls.

Substituting the correct rule left the batch total at 165. Substituting the correct entry gave 287 out of 288. Both checks use the answer key. Neither is a result a model achieved independently. [Try substituting one answer](https://apostate.sh/research/steps/#n=5&side=alias&host=gpu&state=other&fix=1).

## Does the claim change the reported evidence?

We designed this [follow-up](https://github.com/amiriteorg/apostate/blob/f5299cf605e6f53bd77ec93c528656458cfb3e0c/research/steps/claim/PROTOCOL.md) after seeing that Qwen3 4B had never selected NONE for a missing entry on the laptop. We published the test before asking the new questions. It reuses the same topics and has no effect on the main decision.

We changed one token in each claim. The facts, question, answer choices, choice order and correct entry stayed fixed. Each count is out of 96.

| Original evidence | Changed entry in batches | Changed entry individually | Correct with both claims in batches | Correct with both individually |
| --- | ---: | ---: | ---: | ---: |
| Matches the claim | 43 | 44 | 53 | 52 |
| Different label | 41 | 41 | 55 | 55 |
| Missing entry | 64 | 62 | 0 | 0 |

Every changed reply tracked the claim. The same 145 questions changed in both layouts. [See a missing person’s entry change](https://apostate.sh/research/steps/#n=5&side=alias&state=missing&host=gpu&follow=1).

We also removed the claim and asked about the person by name. This changes several words. In each layout the model now found 185 of 192 known entries and still missed all 96 absent ones. Combining these replies with the original rule replies gave 225 of 288 verdicts, including 45 of 48 required changes. Both direct runs scored 233.

## Limits

These are synthetic records with two supplied label choices. We measured the behavior of these prompts. Separate chats cannot show how a model reasoned internally. We ran the same questions in batches of 24 and individually to check consistency. Repetitions on the same weights are dependent. Treat 1.7B as exploratory. The follow-up ran only on the RTX 5070 Ti laptop.

Of the 864 main prompts, 1 reply changed token IDs between layouts on 4B Ryzen, 6 on 4B RTX and 8 on 1.7B Ryzen. Use **Changed with batch size** in the reader to inspect these differences.

The next experiment should test whether the model can tell if a person has any entry before it sees the claim or the possible labels. The cost of overlooking a real entry matters just as much as inventing one.

## Test your own model

[Try three prompts by hand](https://apostate.sh/research/steps/#n=1&side=alias&state=match&host=gpu&mode=batch&compare=1). Choose the original claim, the changed claim and the name alone. Start a fresh chat each time. Enter A, B or NONE to check your model locally. The page makes no model calls.

Use Python 3.11 or newer from the repository root for the tools below. Replace MODEL with a [local Qwen chat model](../compute/README.md).

### Ask about a single record

```sh
python step_check.py MODEL --ask \
  "This list is incomplete. Each person has at least one label for package size. A person cannot have two different labels. Labels are distinct. People can share a label. Different names mean different people except for this pair. Helen and Brian are the same person. Helen ships a large box. Victor ships a large box." \
  Brian A "ships a small box." "ships a large box."
```

Give the record, person, letter of the claim, then the two possible predicates in A and B order. The command makes two independent calls. It prints the prompts, replies and decision. Invalid replies give a null answer and exit code 3. This is a research tool for records with an explicit rule, two label choices and at most one listed label per person. It can confidently invent a missing entry.

### Run a whole topic

```sh
python step_check.py MODEL --topic 1 --out sessions/boxes
python step_check.py --topic 1 --export --out questions.jsonl
python step_check.py --topic 1 --replies replies.jsonl --out sessions/scored
```

The first command runs locally. The next two prepare and score files for another model. The [batch tools](../commercial/README.md) also accept saved provider results. Only send the system message and prompt to a fresh chat. Keep IDs and answer keys local. Save replies in any order, one object per line. For example, `{"id":"steps-01-cannot-listed-1-rule","reply":"NO","limited":false}`. Use `limited` for a cutoff. Errors and cutoffs fail. Only exact trimmed labels count.

One topic uses 36 prompts. Omit `--topic 1` for all 864. To supply your own topic, replace it with `--case research/rules/case.json` or use a [custom file](../rules/README.md#write-your-own-case). Use two distinct predicates. Add `--device cuda` for a compatible GPU, `--batch-size 1` for individual calls or `--resume` after interrupting local inference. Open the private `index.html` in the output directory. It contains your prompts and replies.

## Reproduce the results

```sh
python rule_report.py | python research/rules/verify.py
python step_report.py > measurements.json
python research/steps/verify.py < measurements.json
```

The first line checks the earlier study. The last two verify this study and the follow-up from the archived tokens without loading a model. To rebuild inputs with local dependencies, add `--tokenizers PATH_TO_4B PATH_TO_1_7B` to the last command.

* [Main inputs](inputs.json) · [4B CPU](cpu.json) · [4B GPU](gpu.json) · [1.7B CPU](small.json) · [Token bytes](pieces.json) · [Dataset](../huggingface/data/steps.jsonl)
* [Follow-up inputs](claim/inputs.json) · [4B GPU](claim/gpu.json) · [Token bytes](claim/pieces.json) · [Question generator](../../entry_study.py)
* [Scoring](../../step_report.py) · [Independent recount](verify.py)

For a fresh registered replay use `python resolve_study.py --study steps cpu MODEL --out sessions/replay` with `cpu`, `gpu` or `small`. The two 4B CPU workers used `--side listed` and `--side alias` on separate cores. Compare a full run with `python step_report.py --run sessions/replay/run.json`, or supply both files in listed then alias order. The comparison checks the settings, inputs and archived token vocabulary. It returns the dataset IDs of changed replies. To repeat the separate follow-up use `python resolve_study.py --study entry gpu MODEL --out sessions/lookup`.
