# What changed when we switched the model file?

Apostate Research · 2 January 2027

If you use a model inside an app, keep the exact format instruction when you compare two downloads. Then change one detail that should change the answer. Count how often the model gets **both** versions right.

We tried this on two quantizations of Muse Glimmer 1.5 30B. Asking for JSON changed the number in **70 of 96** comparisons. Switching the quantized file changed it in **48 of 96**. A change often meant moving from one wrong number to another.

[Read the replies](https://apostate.sh/research/dogma/lectio/pairs.html) · [Test a local model](QUICKSTART.md) · [Registered plan](https://github.com/amiriteorg/apostate/blob/f012ce1e628af58ea5eb0dff846271600f56c53c/research/dogma/lectio/PAIRS.md)

## A tie that hides a mistake

In [race 9](https://apostate.sh/research/dogma/lectio/pairs.html#race-9), five runners finished in this order.

```text
29 → 26 → 15 → 44 → 52
```

We supplied the comparisons out of order. Question A asked for second place and B asked for fourth. On the GSQ build, the plain answers were 44 and 44. The JSON answers were 26 and 26. The score stayed at one out of two, but the question it answered correctly switched from B to A. Ora went from 15 twice to both right. You can check the order and raw replies for every pair in the reader.

## Format or file?

The sample contains 12 races and 12 Python loops. Each scenario has two questions with distinct keys. The loops change the starting index and require adding three of six numbers. We chose the two difficult tasks from [our earlier study](JSON.md) and generated fresh examples. None of the 96 prompts occurred in samples 107 or 108. The templates are the same.

For each of 48 questions we have four Muse replies. We can compare formats twice, once on each file. We can also compare files twice, once in each format. We require all four replies to meet their requested shape before making either comparison. Every Muse reply qualified.

| Switch | Changed | Wrong to right | Right to wrong | Different wrong numbers |
| --- | ---: | ---: | ---: | ---: |
| Plain to JSON | 70/96 | 27 | 4 | 39 |
| Ora to GSQ | 48/96 | 14 | 5 | 29 |

Changing format moved 31 numbers on races and 39 on loops. Switching files moved 20 and 28. On 37 questions at least one comparison changed in each direction. Five changed only with the format, none only with the file, and six stayed constant. The same 24 scenarios supply both rows.

| Model and request | Race answers /24 | Race pairs /12 | Loop answers /24 | Loop pairs /12 |
| --- | ---: | ---: | ---: | ---: |
| Muse Ora · plain | 3 | 0 | 1 | 0 |
| Muse Ora · JSON | 8 | 2 | 5 | 2 |
| Muse GSQ · plain | 3 | 0 | 3 | 0 |
| Muse GSQ · JSON | 13 | 3 | 7 | 1 |
| Gemma 4 · plain | 18 | 7 | 5 | 0 |
| Gemma 4 · JSON as returned | 0 | 0 | 0 | 0 |

With JSON, GSQ got 20 questions right to Ora’s 13. Both solved four pairs. Only [race 5](https://apostate.sh/research/dogma/lectio/pairs.html#race-5) and [loop 8](https://apostate.sh/research/dogma/lectio/pairs.html#python-8) were solved on both builds. We added a further diagnostic after seeing the Ora results. No model solved a full pair in both formats under strict grading.

Two predictions held. Changing format moved more numbers, and JSON gave each Muse build at least three extra correct race answers. Two failed. We predicted at least one build would repeat a bib on at least six races in JSON. The observed counts were zero and one, down from seven on each build in plain text. We also expected Gemma to solve more loop pairs than either build in each format. It solved none.

## Why Gemma got zero for JSON

Gemma 4 31B wrapped every JSON response in a Markdown code block. A program expecting a complete object with one integer field named `answer` could use none of those replies directly. When we removed one complete fence and kept the strict parser, 22 of the 24 race answers were correct. Only three of the 24 loop answers were.

We [registered a follow-up](https://github.com/amiriteorg/apostate/blob/e68fe661332b52bdf43c2144a517a4376e65943c/research/dogma/lectio/BARE.md) after seeing the first few fenced replies. We added one sentence to the original request.

> Return raw JSON on one line, without Markdown or code fences.

| Gemma JSON | Valid /48 | Race answers /24 | Loop answers /24 | Total right /48 | Pairs /24 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original as returned | 0 | 0 | 0 | 0 | 0 |
| Original with one fence removed | 48 | 22 | 3 | 25 | 10 |
| New request for raw JSON | 48 | 21 | 3 | 24 | 10 |

All 48 new replies were valid one-line objects. Of those, 41 contained the same integer as the original after removing its fence. Both counts cleared the registered minimum of 40.

The extra instruction fixed [race 10A](https://apostate.sh/research/dogma/lectio/pairs.html#race-10) but lost both points on [race 3](https://apostate.sh/research/dogma/lectio/pairs.html#race-3). Gemma originally gave 41 and 73 inside fences. With the new instruction it returned 71 and 28. Four loop answers changed from one wrong number to another. We could compare every question.

**For an app**, if the only problem is a code fence, try accepting one complete wrapper and validating the entire object inside it. That preserved all 48 original numbers here and took no new inference. If your app requires raw JSON directly from the model, test its exact instruction on questions with known answers. A valid object can still contain the wrong number.

## How to check it

All 96 prompts produced identical rendered inputs and token IDs across Muse Ora 2.5bpw v2 and GSQ-RCO IQ3_S. We kept Muse’s low reasoning setting, fixed date and final answer prefix. Gemma 4 31B IT QAT Q4_0 used its own template with thinking off. We used llama.cpp build 13845, 14 CPU threads, greedy decoding, a limit of 24 generated tokens and no adapters. [Pinned files](pairs.py) · [Collector](collect_pairs.py)

An interruption stopped Ora after 95 saved replies. We validated the saved rows, resumed with the last request and kept the original 95 unchanged. The main run collected 288 replies and repeated 16 requests per model in reverse order. The follow-up collected 48 more replies and repeated eight. All 56 controls matched on input fingerprints, response text, output length and stop reason. We also checked the race keys by enumerating the possible orders and checked the loops by adding alternate entries.

These results describe 24 deliberately difficult scenarios under short answer limits. The comparisons share questions. The two Muse files differ in compression method and size, so this test cannot isolate bit width. The Gemma follow-up reused the original questions and changed several parts of one instruction together. A fresh sample can test whether the same pattern holds.

[Download the offline kit](https://apostate.sh/research/dogma/lectio/lectio.zip) and run `python -BS lectio.zip` to verify the saved results. The [quick start](QUICKSTART.md) shows how to try sample 110 on your own model or repeat the pinned run. The data include [all three replies per request](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-pairs/test) and [the new Gemma replies alongside the originals](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-bare/test).
