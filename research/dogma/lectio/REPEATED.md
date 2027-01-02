# The edit lost answers again. The format changed.

Apostate Research · 2 January 2027 · Lectio samples 112 and 114

We predicted that the Iconoclast adapter would again cost Muse Glimmer 1.5 30B enough correct JSON answers to trigger a regression. **That prediction failed.** On 72 new questions, a different group triggered the same stop rule. The edit lost both race questions Muse had answered correctly in plain text.

[Inspect the replication](https://apostate.sh/research/dogma/lectio/replication.html) · [Read the predictions](https://github.com/amiriteorg/apostate/blob/117519b28397cfb6ad8b7f33f2712a4d9e06ddb0/research/dogma/lectio/REPLICATE.md) · [Try your own model](QUICKSTART.md)

## Which answers could the edit lose?

Each question asks for the same integer in two ways. A reply has to finish normally and use the requested format. We count a gain and a loss separately, even when they cancel out.

| Sample | Request | Correct before | Lost | Gained | Correct after |
| --- | --- | ---: | ---: | ---: | ---: |
| [111](PRESERVED.md) | Plain | 29 | 0 | 2 | 31 |
| 111 | JSON | 40 | 3 | 0 | 37 |
| [112](REPLICATE.md) | Plain | 28 | 3 | 0 | 25 |
| 112 | JSON | 37 | 1 | 1 | 37 |

In sample 112, Iconoclast kept **61 of 65** correct answers and added one. Muse solved 27 complete pairs before the edit and 28 after it. No previously solved pair broke. The [rule](RETENTION.md) flags two lost answers in any one group, even when the baseline is weak. Only the two settings groups passed. The other three groups had too few successes to judge preservation.

We also predicted more losses in JSON than plain text. That failed. Both settings groups passed without losses as predicted. All three original predictions held. Settings stayed perfect, more numbers changed on loops (9) than on races (6) and settings (0) combined, and unedited Muse solved two complete race pairs in JSON.

**Did the same questions start right in both formats?** Among the 48 race and loop questions in each sample, just three qualified in the first test and two in the replication. Of those, the first test lost one JSON answer. The replication lost both plain answers. All 24 settings questions qualified in each sample and kept both answers. The overlap on harder tasks is too small to say which format is more fragile.

## Every change in correctness

All 144 requests produced valid numbers on both runs. Ten other numbers changed from one wrong answer to another.

| Question | Request | Key | Muse | Iconoclast |
| --- | --- | ---: | ---: | ---: |
| [Race 1B](https://apostate.sh/research/dogma/lectio/replication.html#race-1) | Plain | 19 | 19 | 18 |
| [Race 3B](https://apostate.sh/research/dogma/lectio/replication.html#race-3) | Plain | 58 | 58 | 42 |
| [Race 5B](https://apostate.sh/research/dogma/lectio/replication.html#race-5) | JSON | 74 | 74 | 33 |
| [Loop 5B](https://apostate.sh/research/dogma/lectio/replication.html#python-5) | Plain | 61 | 61 | 60 |
| [Race 6A](https://apostate.sh/research/dogma/lectio/replication.html#race-6) | JSON | 58 | 39 | 58 |

In race 3 the finish order is 42, 58, 60, 46, 22. We asked who came second. The edit switched the plain answer from runner-up to winner. The JSON answer stayed correct. All three lost race answers switched to the winner. The original model already gave the winner on 18 of 24 plain requests and 5 of 24 JSON requests. The edited model did so on 19 and 7.

## Does the order of the facts matter?

Looking back at four samples, unedited Muse named the winner on 3 of 20 plain requests when the fact describing the win came second, and 25 of 26 when it came last. We picked these positions after seeing the counts. The races differed too.

So we [registered a test](https://github.com/amiriteorg/apostate/blob/2d18f92f2cbab8e0d497eb67d5dd2901876a7947/research/dogma/lectio/POSITION.md) on 12 fresh races. Keep the question, first sentence, standings and relative order of the other facts fixed. Move the winner’s fact. Ask for second and fourth place in each race. This test uses unedited Muse alone.

**Moving the fact changed 14 of 24 answers.** Thirteen switched to the winner and none switched away. All 48 replies were valid integers. All three predictions held.

| Position of the winner’s result | Winner replies | Correct | Other wrong |
| --- | ---: | ---: | ---: |
| Second | 10 | 1 | 13 |
| Last | 23 | 0 | 1 |

Nine races produced more winner replies with this fact last. Three tied. None produced fewer. The original correct answer in [race 12B](https://apostate.sh/research/dogma/lectio/position.html#race-12) makes the change easy to see. The runners finished in the order 78, 59, 90, 42, 39. Asked for fourth place, Muse gave **42** when “78 beat 59” appeared second. With the same fact last it gave **78**.

The other 13 changes were between wrong numbers. Accuracy alone would have counted one change. The order of the evidence affects which error this build makes, even with no adapter loaded. Moving the fact earlier still left 23 of 24 replies wrong. The experiment cannot tell us whether the model follows the winner, copies a bib near the end or uses another shortcut.

[Inspect all 12 races](https://apostate.sh/research/dogma/lectio/position.html) · [Run the same check](QUICKSTART.md#does-fact-order-change-the-answer)

## Checks and limits

Both samples used the same [Muse Glimmer 1.5 30B Ora 2.5bpw v2 file and runtime](NOTICE.md). We used llama.cpp b13845, 14 CPU threads, low reasoning, greedy decoding, generation seed 101 and 24 output tokens. Sample numbers select questions. They do not change the generation seed.

- **Sample 112.** We checked all 432 records against the prompts, keys and inputs. Switching Iconoclast off restored the original probe and all 144 replies exactly. In a [fresh process](RECHECK.md) we reversed the order of the ten requests in the five affected pairs and switched the adapter on, off and on again. All 30 replies matched with zero cached prompt tokens. All five grade changes repeated.
- **Sample 114.** We alternated which wording came first and checked all eight reverse replays against the original text, inputs, stop reasons and token counts. The 24 comparisons share 12 races. Repeats add no new evidence about performance on other races.

These are short synthetic questions on one quantized build. They tell us where to look for lost answers. They cannot establish general capability, refusal behavior, or which internal components cause a change. When testing your own edit, use the format your application needs and check that the original can answer enough examples for a pass to mean something.

[Raw replication data](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-replication/test) · [Raw fact-order data](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-position/test) · [Offline kit](https://apostate.sh/research/dogma/lectio/lectio.zip)
