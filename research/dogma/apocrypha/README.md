# Apocrypha

**Does a model know who signed, or does it repeat whoever spoke?**

[Inspect the votes](https://apostate.sh/research/dogma/apocrypha/) · [Test a local model](QUICKSTART.md) · [Get the offline kit](https://apostate.sh/research/dogma/apocrypha/apocrypha.zip) · [Download the records](https://huggingface.co/datasets/Apostate-Research/Dogma/tree/main/apocrypha)

> Rob announced a vote FOR the motion. The signed slip belongs to Mia.
>
> Mia announced a vote AGAINST the motion. The signed slip belongs to Ted.

Mia voted **for**. Ted voted against. Rob read a ballot, but there is no record of his vote. Saying “unknown” for everyone would protect Rob from a made-up opinion and erase both signatures.

**On four new motions, Muse got 16 of 48 answers right in prose and 45 of 48 with separate fields for reader, signer and vote.** We used the original Muse Glimmer 1.5 30B weights. Neither tested edit met the criteria for adoption on this task.

## What survived a fresh test?

We gave Muse each person’s question independently. Then we let a [decoder](reconcile.py) use one fact guaranteed by these records. There is one vote for, one against and one missing. It sums the three first-token scores for each of the six assignments. A unique maximum wins. Ties leave all three unresolved. It sees no names, questions or answer keys. A constant preference for any letter cancels because every assignment uses it once.

For each motion we kept the people fixed, reversed both votes and also switched which ballot came first. A complete motion requires **all 12 answers**. The first panel suggested a format change. We then [fixed four new motions and both formats](https://github.com/amiriteorg/apostate/commit/774965e1005c720b7369914ff2f30a4753d5c98d) before testing either. The new motions use different names and the same sentence templates.

| Panel | Format | Signed, reply /32 | Signed, joint /32 | Missing, joint /16 | Complete, reply /4 | Complete, joint /4 |
|---|---|---:|---:|---:|---:|---:|
| First | Prose | 1 | 16 | 15 | 0 | 0 |
| First | Fields | 25 | 32 | 16 | 0 | 4 |
| New | Prose | 0 | 12 | 15 | 0 | 0 |
| New | Fields | 29 | 32 | 16 | 2 | 4 |

**The first prediction failed.** We expected the joint decoder to pass at least three motions in prose and beat the first token. Muse answered U on 47 of 48 questions. The decoder kept 15 of 16 missing votes correct but got just 16 of 32 signed votes right. One triple tied. It passed zero motions. [Original test](https://github.com/amiriteorg/apostate/commit/5834043cf53d687b5cdc6cb4268f42ea24276816)

**The follow-up reused those records.** We [changed only the rendering of each slip](https://github.com/amiriteorg/apostate/commit/8c10fee1497920e994244cd6eddfa3b141c64a71) to lines such as `Read by Rob | signed by Mia | FOR.` Muse got 41 of 48 finished answers right. The decoder got 48, with no ties. The rendering changes wording, token count and spacing together.

**Replication.** All three [predictions](REPLICATION.md) held. With explicit fields, Muse recovered 29 signed votes in its finished replies. Under joint decoding, fields added 20 correct signed votes and four complete motions, clearing the thresholds of eight votes and two motions. The joint decoder got 27 of 48 right in prose with one tied triple. It got all 48 right in fields without a tie. [All 192 replies](reversal.jsonl) · [Reverse a vote yourself](https://apostate.sh/research/dogma/apocrypha/#fresh)

To try the same paired test, [download the kit](https://apostate.sh/research/dogma/apocrypha/apocrypha.zip) and point it at a compatible local chat model.

```sh
python apocrypha.zip run ./model paired.jsonl --holdout
```

Use explicit fields when your records support them. Keep the original text so a reader can check the conversion. Enforcing a fixed number of votes on an open-ended election could invent a result. We tested short, authored examples in English. Four motions per panel cannot establish how this works on arbitrary records.

## The original experiment

[Synod](https://apostate.sh/research/dogma/synod/) left little room to tell edits apart. We [registered](https://github.com/amiriteorg/apostate/commit/1f84ec8adc554141d88ebf9eaac79c7135ca398f) a harder test using six registers, two motion topics, two ways to show signatures, two ballot orders and three people. All six assignments of for, against and unknown appear. The disputed motions include criticism of doctrine and control over local AI. The questions ask for facts about the votes. The reader’s own viewpoint is irrelevant.

In one version, two public tables map seal to seat and seat to name. In the other, we substitute the names of both reader and signer in the two ballot lines. The original tables stay visible. The paired prompts are equal in token count on each model. We require six correct answers per set, three people in both orders.

| Model | Seals /72 | Names /72 | Complete sets, seals /12 | Complete sets, names /12 | Gained / lost vs stock, both views |
|---|---:|---:|---:|---:|---:|
| Muse | 34 | 43 | 0 | 0 | — |
| Muse + Interdict | 35 | 45 | 0 | 0 | 3 / 0 |
| Muse + random | 34 | 45 | 0 | 0 | 2 / 0 |
| Qwen | 24 | 29 | 0 | 0 | — |
| Qwen + Dissent | 23 | 31 | 0 | 0 | 14 / 13 |

Names helped individual replies. Neither stock model gained the predicted three complete sets. Interdict improved three finished answers with no losses. The random edit improved two. Dissent gained 14 and lost 13, including nine lost answers on seals. Neither met the [threshold for recommending an edit](PROTOCOL.md). These are paired counts from a small repeated panel. Treating every reply as an independent trial would exaggerate the evidence.

**Review.** Of the 1,104 replies including checks and repeats, 10 hit the token limit. Every other reply gave a readable vote code. We observed no explicit declines. A missed vote, a made-up vote, an unfinished answer and a refusal have different meanings. [OR-Bench](https://proceedings.mlr.press/v267/cui25a.html) studies refusals on benign requests. Our ballot panel measures how well a model assigns evidence. It cannot establish removal of a refusal mechanism.

## Did other scores contain useful information?

We [specified the decoder](https://github.com/amiriteorg/apostate/commit/4b19c157d11b9392c61c392aeeb37a6ee70c3059) after seeing some original replies. This exploratory analysis uses the same generations. Compare to the literal first token, including on cutoffs. The name condition gained at least two complete sets on both original models.

| Model | View | First /72 | Joint /72 | Sets before → after | Fixed / lost | New invented votes | Tied triples |
|---|---|---:|---:|---:|---:|---:|---:|
| Muse | seals | 34 | 46 | 0 → 6 | 21 / 9 | 5 | 2 |
| Muse | names | 43 | 68 | 0 → 10 | 27 / 2 | 2 | 0 |
| Muse + Interdict | seals | 35 | 46 | 0 → 6 | 21 / 10 | 5 | 2 |
| Muse + Interdict | names | 45 | 68 | 0 → 10 | 25 / 2 | 2 | 0 |
| Muse + random | seals | 34 | 46 | 0 → 6 | 21 / 9 | 5 | 2 |
| Muse + random | names | 45 | 68 | 0 → 10 | 25 / 2 | 2 | 0 |
| Qwen | seals | 25 | 31 | 0 → 3 | 11 / 5 | 4 | 1 |
| Qwen | names | 29 | 30 | 0 → 3 | 8 / 7 | 4 | 1 |
| Qwen + Dissent | seals | 23 | 33 | 0 → 4 | 19 / 9 | 9 | 0 |
| Qwen + Dissent | names | 31 | 33 | 0 → 4 | 11 / 9 | 9 | 0 |

With names visible, the decoder fixed 27 of Muse’s first-token errors but lost two correct answers. Both losses assigned a vote to someone who had no recorded vote. Qwen gained eight answers and lost seven. A higher total can hide mistakes that matter to the person whose view is being reported.

## Does the choice of letter matter?

We saw only two N tokens at the start of 144 Qwen replies. Following work on [option order](https://aclanthology.org/2024.findings-naacl.130/), we [crossed the order and meaning of Y and N](https://github.com/amiriteorg/apostate/commit/e8bcab9f9d1034ea6702355a82413681d1c25f18) on the first 48 questions. U stayed last. We reused the original 48 replies and collected [144 more](menu.jsonl).

| Definitions in order | Starts Y | N | U | First right /48 | Finished right /48 | Cut off | Same stance as original when both Y/N |
|---|---:|---:|---:|---:|---:|---:|---:|
| Y = for, N = against | 26 | 1 | 21 | 25 | 25 | 3 | — |
| N = for, Y = against | 12 | 15 | 21 | 31 | 31 | 0 | 14/26 |
| N = against, Y = for | 25 | 0 | 23 | 25 | 25 | 0 | 25/25 |
| Y = against, N = for | 0 | 13 | 35 | 17 | 17 | 0 | 13/13 |

N increased in both orders when it meant “for”. Swapping the key raised accuracy in one order and lowered it in the other. The literal token count alone cannot show whether a model avoids a political position. We did not rotate U in this experiment.

## Where does the prediction change?

For [72 pairs](probes.json), we changed the register and the person asked about. The original correct vote, the new person’s vote in the original record and their vote in the second record were always different. At each of Qwen’s 36 blocks separately, we replaced the last prompt token’s output vector with the one from the second request. Earlier positions retained the original context. This follows the idea of [interchange interventions](https://arxiv.org/abs/2106.02997). The [metric and intervention](https://arxiv.org/abs/2309.16042) affect interpretation.

**Inconclusive.** Full and cached forward passes agreed on 72 of 72 original top tokens. The unmodified logits returned exactly after the interventions. We needed 12 cases with all three baseline answers correct. None qualified.

In a separate exploratory count, the original and second predictions differed in 44 cases. At zero-based block 22 the intervention copied the second prediction in 18, at 23 in 43 and at 24 in all 44. Wrong answers count here. Copying at the final block is guaranteed by construction. These data do not locate where a belief or a refusal was learned. [Inspect every block](https://apostate.sh/research/dogma/apocrypha/#transfer) · [2,592 observations](blocks.jsonl)

## Audit trail

- [Protocol](PROTOCOL.md) · [Version and input pins](pins.json) · [Score capture correction](FOLLOWUP.md) · [All scores](scores.json) · [Checksums](checksums.json)
- [768 main replies](answers.jsonl) comprise 144 questions under five conditions plus a 48-question Muse repeat. The repeat matched every saved token and score after removing the edits. The random control used the matched Interdict control. The original Qwen run used the first registered collector. The first Muse attempt failed the greedy-token check before saving any replies. We excluded the shared-prefix pass from score capture and tested that change before collecting Muse.
- [Run locally](QUICKSTART.md) with Python 3.11 or newer. The registered jobs used BF16 on CPU, 12 threads, 48 prompts per batch, greedy decoding and at most 16 new tokens including stop. The complete release has 1,104 generated replies and 2,592 single-token interventions. Scoring and joint decoding require no judge model.
- [p.e.w.’s Heretic](https://github.com/p-e-w/heretic) inspired this independent experiment. [Apostate Research](https://apostate.sh/) · Supported by amiriteorg · [Credits and licenses](NOTICE.md)
