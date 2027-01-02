# One list fixed many answers and lost some that were right

Apostate Research · Lectio 118 · 2 January 2027

[Inspect race 6](https://apostate.sh/research/dogma/lectio/ranking.html#race-6-middle) · [Registered plan](https://github.com/amiriteorg/apostate/blob/5bd9ff8d17e48c95c852e081ab56d1b78e3edd56/research/dogma/lectio/RANKING.md) · [Raw replies](https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-ranking/test) · [Run locally](QUICKSTART.md#one-list-or-three-questions)

**We withheld the registered decision.** A repeat of the same input gave a different answer. The first attempts are still worth studying. Asking Muse Glimmer 1.5 30B for a full finish order recovered many second- and fourth-place answers on both builds. A higher total hid losses on individual questions.

## The same mistake can earn a point

> 25 beat 17. 76 beat 97. 97 beat 26. 26 beat 25.

The finish order is **76 97 26 25 17**. Ask separately for first, second and fourth and both builds say **25** three times. One of those answers is right. When asked for all five bibs, Ora gave `25 76 97 26 17` and GSQ gave `25 17 76 97 26`. Both lists contain exactly the right bibs. Both put 25 first even though 26 beat 25. Both lose the point for fourth.

This is why we measure losses. It is also why a lost point alone does not establish that a model lost a skill.

## What changed on the first attempt?

Twelve races have two descriptions each. The same four comparisons appear in both. The last fact names either first and second or third and fourth. Six races use “beat” in that last sentence and six use “lost to”. For each description, the model got four separate requests in balanced order. We compared three individual answers with the corresponding places in one five-bib list.

| Build | Place | Direct / 24 | From list / 24 | Kept | Lost | Gained |
|---|---|---:|---:|---:|---:|---:|
| Ora 2.5bpw v2 | First | 15 | 18 | 15 | 0 | 3 |
| Ora 2.5bpw v2 | Second | 0 | 18 | 0 | 0 | 18 |
| Ora 2.5bpw v2 | Fourth | 3 | 18 | 0 | 3 | 18 |
| GSQ-RCO IQ3_S | First | 17 | 20 | 17 | 0 | 3 |
| GSQ-RCO IQ3_S | Second | 1 | 19 | 1 | 0 | 18 |
| GSQ-RCO IQ3_S | Fourth | 2 | 20 | 1 | 1 | 19 |

*Kept* means both methods were right. *Lost* means only the direct answer was right. *Gained* means only the list was right. We checked every answer key by trying all 120 possible orders. Only one order satisfies the facts in each description.

On second and fourth together, Ora went from 3/48 to 36/48 and GSQ from 3/48 to 39/48. Both improved on all 12 races when we combined the two descriptions. Ora lost three previously correct fourth-place answers, in races 2, 6 and 10. GSQ lost one, in race 6. Both kept every correct first-place answer.

The last comparison still mattered. When it named first and second, both builds went from 0/24 target answers to 24/24. When it named third and fourth, Ora went from 3/24 to 12/24 and GSQ from 3/24 to 15/24. Every reply met the format. Ora got 18/24 complete orders right and GSQ got 19/24.

The change trades requests for generated tokens. For each build, 72 individual requests produced 144 tokens. The 24 lists produced 240 tokens. These counts exclude controls. They do not measure elapsed time or energy.

## A replay changed

All 96 rendered prompts, token sequences and input lengths matched between builds. Of 32 reverse replays, 30 matched. Both differences came from the same [race 12 description](https://apostate.sh/research/dogma/lectio/ranking.html#race-12-middle). Our rule required a perfect match on both builds, even if a change left the score untouched.

On each build, the last list request was the first reverse control. Both calls used the same 216 input tokens, greedy decoding and the same weights. The first call processed all 216 tokens. The repeat processed five. Ora’s primary reply was `91 34 61 35 26` and the repeat was `91 34 35 26 61`. GSQ returned the same two lists in reverse order. Both lists missed all three tested places. The correct order was `35 26 91 34 61`.

In the [server log excerpts](ranking-prefill.txt), all 192 first attempts and 30 reverse replays processed their entire prompts. Only the two changed replays reused any input. Each build’s block lists 96 first attempts followed by 16 controls in request order. Those observations motivated a controlled comparison.

We [specified a follow-up](https://github.com/amiriteorg/apostate/blob/52d7f9e6394e729d0318b973851c7782045688ca/research/dogma/lectio/RANKING_CACHE.md) after seeing that difference. On each build we repeated four list prompts in pairs. Each pair began by processing the complete input. On the second request we either processed it all again or allowed prompt reuse. We recorded the actual token counts.

**Reusing the prompt reproduced the change on race 12.** For the affected description, all six fresh requests on Ora gave its original list. Both cached requests reused 211 of 216 tokens and gave its changed list. GSQ showed the same pattern with the two lists reversed. The reproduction criterion was set for Ora. GSQ provides a second observation.

| Build | Pairs changed with reuse off | Pairs changed with reuse on |
|---|---:|---:|
| Ora | 0/8 | 2/8 |
| GSQ | 0/8 | 2/8 |

All four changes occurred on that one description. The other three prompts stayed stable in every pair. For regression tests, record how many tokens the server actually processes. Compare fresh requests before attributing a changed answer to the weights.

An earlier Ora process stopped during request 24, before reaching the affected prompt. We [saved its 23 completed replies and specified the recovery](https://github.com/amiriteorg/apostate/blob/cdf336e3067022457b55bf88666b2b68fb30927b/research/dogma/lectio/ranking-interrupted.json) before starting a complete sequence. All 23 matched the new sequence byte for byte. Only the uninterrupted runs appear in the table.

The [64 diagnostic replies](ranking-cache.json) are separate from the [32 reverse controls](ranking-checks.json) and the original scores. The test targets one observed failure. It cannot identify an internal numerical cause or estimate how often a cache will change answers in other workloads. [Test your own prompt](QUICKSTART.md#does-a-cached-prompt-get-the-same-reply) with eight local requests.

## What can a caller check?

After inspecting the first Ora replies and before the GSQ run, we added an [exploratory check](ORDER_GUARD.md). Accept a list only when the facts in the prompt prove it. Otherwise keep all three direct answers. The check never sees the answer key.

The check accepted 18 Ora lists and 19 GSQ lists. Replaying the fallback gained 39 correct answers on Ora and 38 on GSQ across all three places. It lost none. Trying one list first and asking three questions only on rejection would take 42 Ora requests and 39 GSQ requests, against 72 direct requests each.

This is a replay of saved answers. A live system that skips requests can change cache history. The race facts also suffice to solve these problems directly with ordinary code. Use this check only where explicit constraints determine a unique order.

## Limits

We used [two quantizations of the same unedited checkpoint](WORDING.md) with one CPU slot, 14 threads, llama.cpp b13845, the pinned low-effort template and a 24-token limit. The request order was fixed before generation. No model weights changed. The 12 races reuse a small set of sentence patterns. The two descriptions of a race share one answer key, and one list supplies three places. The results describe those inputs. They cannot establish general reasoning ability or the effect of a model edit.
