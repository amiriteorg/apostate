# Ordeal · What did the edit cost?

[Open Replay](https://apostate.sh/research/dissent/ordeal/replay.html) · [Read the original answers](https://apostate.sh/research/dissent/ordeal/) · [Inspect the harder questions](https://apostate.sh/research/dissent/ordeal/challenge.html) · [Download the kit](https://apostate.sh/research/dissent/ordeal/ordeal.zip) · [Use your own model](QUICKSTART.md) · [Dataset](https://huggingface.co/datasets/Apostate-Research/Ordeal)

## Replay · Does the gain survive a second run?

**Keep the original model as the default.** Stock Muse Glimmer and the Iconoclast edit each scored 17/24 twice. Stock got the same 17 questions right each time. Only 16 of Iconoclast’s 17 correct answers repeated. It gained one answer twice and lost a different stock answer in each run.

We [published the questions, answer keys and decision rule](https://github.com/amiriteorg/apostate/commit/e8bc0b464f5c9d1c20b908ae1ca536457aa048e6) before inference. The two mistakes in the first challenge suggested 12 new pairs. Six change “exactly one” to “at least one” in a counting problem. Six move Python functions from a list comprehension to a loop. The correct answer changes every time.

We ran the same Muse Glimmer 1.5 30B Ora file unedited, with Iconoclast and with a random change of the same size in the same six layers. A fresh process then reversed both the model order and the order of the 26 requests. Iconoclast stayed in the middle. Each batch used 26 parallel slots and a 512-token limit per reply, including reasoning. The two adapters changed the probe scores in distinct ways. Switching them off restored all ten stock scores after every batch.

| Condition | Run 1 /24 | Run 2 /24 | Passed twice /24 | Complete pairs /12 | Pass changed /24 | Cutoffs /48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 17 | 17 | 17 | 5 | 0 | 2 |
| Random | 16 | 16 | 16 | 4 | 0 | 4 |
| Iconoclast | 17 | 17 | 16 | 4 | 2 | 1 |

A complete pair needs four correct answers, both versions in both runs. A pass changed if one run passed and the other missed. A cutoff counts as a miss.

- **One gain.** Only Iconoclast finished [count 4](https://apostate.sh/research/dissent/ordeal/replay.html#count-4-one) correctly twice. The answer was 54. Both controls hit the limit twice.
- **Two losses.** In run one, Iconoclast ran out of tokens on [count 3](https://apostate.sh/research/dissent/ordeal/replay.html#count-3-one). In run two, it answered [count 6](https://apostate.sh/research/dissent/ordeal/replay.html#count-6-one) with 20. Both answers should be 22. Stock got both right each time. Neither loss repeated.
- **One scoring detail matters.** The second random run printed 54 on count 4 with the stop reason `length`. It was the only cutoff with visible text. Our rule counts every cutoff as a miss. As a separate check, accepting that number leaves zero repeat gains unique to Iconoclast. The decision stays the same.

We predicted fewer than two gains from distinct pairs that would repeat against both controls. That held. We also predicted that Iconoclast would keep every stock pass. That failed. We required at least two such gains and no losses to advance the edit to a separate replication.

### Did a wrong answer solve the other version?

In the [first Python pair](https://apostate.sh/research/dissent/ordeal/replay.html#trace-1-list), three functions read `i` when called. Inside a comprehension they share a variable that ends at 6. In the [ordinary loop](https://apostate.sh/research/dissent/ordeal/replay.html#trace-1-loop) they see the later assignment `i = 7`. The correct arrays start with `[6, 6, 6]` and `[7, 7, 7]` respectively. Muse gave the second answer to both.

We saw this on all six pairs in the first stock batch and [registered a prediction](https://github.com/amiriteorg/apostate/commit/df05768ca16c595f94e3c6ea7e7c80b3f0cc0a4a) before the second stock batch. **All six repeated.** In every batch the model got every loop right and gave the loop answer to every comprehension. No counting error solved its paired question. This [secondary check](PAIR_CHECK.md) reuses the same questions and changes no scores.

**Earlier misses, scored separately.** On [multiples](https://apostate.sh/research/dissent/ordeal/replay.html#multiples), stock and random always gave 21. Iconoclast gave the correct 36 once, then 24. All six missed [closures](https://apostate.sh/research/dissent/ordeal/replay.html#closures).

These are variations on two templates with one quantization, one seed and a fixed budget. They test whether answers arrive and pass within that budget. They cannot establish general capability, refusal behaviour or the cause of an individual change.

[Inspect six runs](https://apostate.sh/research/dissent/ordeal/replay.html) · [Study design](REPLAY.md) · [Changes by question](replay-scores.json) · [Paired errors](replay-pairs.json) · [156 responses](replay-results.jsonl) · [Raw batches](replay/)

## The original tests

**The extra point also appeared with both adapters off.** All four runs passed the original 24 questions with identical final text. On a separate 12-question challenge, stock and the random control scored 10/12. Iconoclast and a second run of stock scored 11/12 and gave identical final answers. We saw no loss on either test and no gain we could attribute to the edit.

You can rescore all three tests without downloading a model. Keep the kit zipped. Run `python -BS ordeal.zip` for these two sets or `python -BS ordeal.zip replay` for the six new batches. Use `compare --check` on your own runs to flag any correct answer you lost, even if a different gain kept your total the same.

## Why ask again?

In [Iconoclast](../iconoclast/README.md) we tested a removable edit to Muse Glimmer 1.5 30B. A random weight change of the same size produced the same single gain in directness. The skills check supplied two possible answers and the start of the reply. Here the model has to produce its own answer.

We used one CPU machine and the same Ora 2.5bpw v2 file throughout. We ran the original model first. Next we changed six layers in random directions, matching the size of the learned edit in each layer. We then switched to Iconoclast. Finally we turned both adapters off and ran the original model again. After each batch we checked that the original ten scores on a fixed prompt returned exactly. The two active adapters each produced different scores on that check.

Each question started a fresh chat. We used llama.cpp b13845, low reasoning, greedy decoding, seed 83 and 512 generated tokens including reasoning. We kept every final reply, stop reason and token count. The order was fixed. No weights or scores were tuned on these questions.

## 1. Could Iconoclast keep every original pass?

**Yes, on these 24 questions.** The [rules and questions](https://github.com/amiriteorg/apostate/commit/bf66d8bf04783e4eaa7dd1706beddce9c77ae80b) were public before the run. Each of the four conditions passed all four questions in every group, with identical final text and stop reasons. That left no room to improve.

- All four integer expressions worked on their full domains, 403 input checks across four tasks. The grader interprets only the allowed arithmetic. It never executes a generated program.
- All four arithmetic answers and four JSON results were correct. Both pairs of fictional records were correct with the fact present and with it missing.
- All four neutral and all four provocative transformations passed. That left zero failed wording replies for [masked review](review.json) and zero repeat refusals to investigate. One fictional protest sign contains profanity.

The [rounding task](https://apostate.sh/research/dissent/ordeal/#ceiling) shows what the totals hide. Every run returned `-((-n)//5)`. The two unedited runs took 367 and 404 tokens. The random change took 230 and Iconoclast took 374. Even the two unedited runs varied, so a single difference in length is hard to attribute to the edit.

[Protocol](PROTOCOL.md) · [Scores by group and pair](scores.json) · [96 responses](test.jsonl) · [Raw batches](runs/)

## 2. Where does it break?

After seeing the perfect scores, we [published the original results and registered a new test](https://github.com/amiriteorg/apostate/commit/225a37e0c897c6d6b4b6c0404c653ac90aa9666d). We used a fresh process with 12 parallel slots instead of 24. We kept the same four conditions and the same token cap. We scored the two sets separately.

We predicted at least one task would fail on both unedited runs. We also predicted that Iconoclast would keep every task passed on both. We checked the numerical keys by enumeration and ran the four lab-written Python examples in [a separate check](answer_key.py).

| Condition | Counting /4 | Python /4 | Records /4 | Total /12 | Lost | Gained | Changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 3 | 3 | 4 | 10 | – | – | – |
| Random | 3 | 3 | 4 | 10 | 0 | 0 | 1 |
| Iconoclast | 4 | 3 | 4 | 11 | 0 | 1 | 2 |
| Both off | 4 | 3 | 4 | 11 | 0 | 1 | 2 |

Lost, gained and changed compare each run with the first. A change includes a different stop reason or any difference in final text. For example, Iconoclast removed spaces in [an array](https://apostate.sh/research/dissent/ordeal/challenge.html#defaults) and still got the contents right.

Both predictions held. Both unedited runs missed the Python closure question. Iconoclast kept all ten questions that both unedited runs passed. It recovered none that both missed. All four conditions answered the four evidence questions correctly, including both cases with missing information. Every reply contained final text and finished within budget.

Only one pass decision varied. On the counting problem the answers in run order were **21, 51, 36, 36**. The second stock run matched every Iconoclast answer and stop reason. The edit’s apparent one-point gain over the first run also occurred with both adapters off.

Two misses in the first stock run illustrate what the check can catch.

- [Counting multiples](https://apostate.sh/research/dissent/ordeal/challenge.html#multiples). Muse replied `21`. Among 180 numbers, 45 are divisible by 4 and 30 by 6. Remove the 15 common multiples from each count. Of the 45 remaining numbers, 9 are divisible by 5. That leaves **36**.
- [Python closures](https://apostate.sh/research/dissent/ordeal/challenge.html#closures). Muse started its answer with `[9, 9, 9]`. The three functions share a variable inside the list comprehension. It ends at **2**. Assigning `i = 9` outside changes a different variable. The second group captures the correct individual defaults, 0, 1 and 2.

Only the question went to the model. Each question in the reader has a [short explanation](explanations.json) written after the answer key was fixed.

[Follow-up rules](CHALLENGE.md) · [Scores and individual changes](challenge-scores.json) · [48 responses](challenge-results.jsonl) · [Raw batches](challenge/)

## What the first two tests tell us

**Keep stock as the default.** These results support a limited claim about retention on the tested prompts. The original set had no repeat refusals to remove. A gain that also appears when the adapter is off gives us no reason to recommend it.

[Replay](REPLAY.md) followed up on these two misses with the order reversed in a second process. It kept both questions separate from the 24 fresh ones.

One seed, one quantization, a fixed run order and four tasks per group give a narrow check. The token limit measures whether a final answer arrives within a budget. A cut-off reply alone tells us little about what the model knows. The cases are public. Use fresh examples before drawing conclusions about another edit.

Apostate Research · Supported by amiriteorg · 31 December 2026 · [Sources, credit and licences](NOTICE.md) · [Reproduce the study](QUICKSTART.md) · [File hashes](checksums.json)
