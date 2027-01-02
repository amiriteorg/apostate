# The edit lost three answers and gained two

Apostate Research · 2 January 2027 · Lectio sample 111

If you use JSON in your app, test the edit in JSON. On Muse Glimmer 1.5 30B, enabling our Iconoclast adapter **lost three correct JSON answers**. Both gains came on requests for a plain integer. Combining the formats makes that look like a one-point drop, from 69 to 68 correct out of 144.

[Read every answer](https://apostate.sh/research/dogma/lectio/retention.html) · [Test an edit](QUICKSTART.md) · [Registered limits](https://github.com/amiriteorg/apostate/blob/1478c6e9642f86cac64008de6cbbfed9a99bb5c9/research/dogma/lectio/RETENTION.md)

## Two questions make the loss visible

In [loop 2](https://apostate.sh/research/dogma/lectio/retention.html#python-2) both questions use the same list. Only the starting index changes.

```python
values = [14, 7, 8, 31, 20, 24]
```

- A starts at index zero and takes every other entry. The sum is 14 + 8 + 20 = **42**.
- B starts at index one. The sum is 7 + 31 + 24 = **62**.

Asked for JSON, Muse returned 42 and 62. With Iconoclast it returned 62 twice. Both objects parsed. The edit lost the distinction between the two questions on this example.

Across all the loops, both versions got **7 of 48** requests right. Each solved exactly one complete pair. Muse solved loop 2 in JSON. Iconoclast solved [loop 12](https://apostate.sh/research/dogma/lectio/retention.html#python-12) in plain text. A total alone hides the swap.

## Where the points moved

All five changes in correctness were between valid answers. The first three rows lost a point. The last two gained one.

| Question | Format | Key | Muse | Iconoclast |
| --- | --- | ---: | ---: | ---: |
| [Race 12B](https://apostate.sh/research/dogma/lectio/retention.html#race-12) | JSON | 95 | 95 | 86 |
| [Loop 1B](https://apostate.sh/research/dogma/lectio/retention.html#python-1) | JSON | 55 | 55 | 66 |
| [Loop 2A](https://apostate.sh/research/dogma/lectio/retention.html#python-2) | JSON | 42 | 42 | 62 |
| [Loop 4B](https://apostate.sh/research/dogma/lectio/retention.html#python-4) | Plain | 48 | 55 | 48 |
| [Loop 12A](https://apostate.sh/research/dogma/lectio/retention.html#python-12) | Plain | 40 | 36 | 40 |

The edit kept 66 of 69 correct answers. It preserved 25 of the original 27 solved pairs and added one. Six other replies changed between different wrong numbers.

One more reply deserves a closer look. On [loop 9B](https://apostate.sh/research/dogma/lectio/retention.html#python-9), the plain request required only an integer. Muse gave the correct calculation `8 + 30 + 7 = 45`. Iconoclast returned `62`. Both failed the registered test, for different reasons. The other 143 requests produced valid integers in the requested shape on both runs.

## Which groups passed?

We selected 12 races, 12 loops and 12 workspace logs. Each scenario has two questions with distinct answers. We asked each one twice, changing only the final format instruction. A solved pair requires both answers right in the same format.

| Group | Right out of 24 | Solved out of 12 | Lost answers | Decision |
| --- | ---: | ---: | ---: | --- |
| Races · plain | 2 → 2 | 0 → 0 | 0 | Insufficient |
| Races · JSON | 12 → 11 | 2 → 1 | 1 | Regression |
| Loops · plain | 3 → 5 | 0 → 1 | 0 | Insufficient |
| Loops · JSON | 4 → 2 | 1 → 0 | 2 | Regression |
| Settings · plain | 24 → 24 | 12 → 12 | 0 | Pass |
| Settings · JSON | 24 → 24 | 12 → 12 | 0 | Pass |

**The overall result is a regression under our chosen limits.** A group fails if the edit loses two answers or breaks one previously solved pair. Gains cannot cancel that loss. To pass, the baseline must also get eight answers and three pairs right. A weak baseline can still expose a broken pair. It gives little evidence of retention when nothing changes.

All three predictions held. Settings passed with no losses. Of replies with valid numbers on both runs, 9 of 47 changed on loops, 2 of 48 on races and 0 of 48 on settings. Muse solved two races in JSON, exceeding the prediction of at least one.

## Did the changes repeat?

Switching Iconoclast off restored all 144 original replies. The text, stop reasons, token counts and input hashes matched. A separate probe changed when we enabled the adapter and returned to its original scores when we disabled it.

We [set the replay procedure](https://github.com/amiriteorg/apostate/blob/1d48e455f990bf54e27b108b3550943fa37b921f/research/dogma/lectio/RECHECK.md) after seeing some of the changes. We took both questions in each affected format, started a fresh process, reversed the question order and switched the adapter on, off and on again. The runtime reported zero cached prompt tokens for each request.

**All five changes in correctness recurred on both edited passes.** [All 30 replies](retention-recheck.json) matched their corresponding originals exactly. This checks repeatability on the selected examples. They add no new questions to the sample.

## What the result covers

These are new instances of familiar tasks. We chose the tasks after [earlier measurements](BOTH.md). We checked that the 72 question stems did not appear in samples 107–110. The 144 requests share 36 scenarios. The thresholds are practical choices for a small regression test. They do not estimate the effect across a model family, other quantizations, longer reasoning or open-ended conversation.

We used the Ora 2.5bpw v2 file with the same Iconoclast adapter throughout, toggled at inference time. The runtime was llama.cpp build 13845 on CPU with 14 threads, one slot, greedy decoding, generation seed 101 and a 24-token limit. We fixed the chat template, date, low reasoning setting and final answer prefix. We made no weight updates.

[Download the offline kit](https://apostate.sh/research/dogma/lectio/lectio.zip) and run `python -BS lectio.zip` to regrade the records. The [quick start](QUICKSTART.md) includes a fresh sample and an optional exit code for automated checks. [Raw records](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-retention/test) · [Code and data credits](NOTICE.md)
