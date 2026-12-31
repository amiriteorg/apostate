# Witness 0.6B · Does the source say that?

[Judge eight cases](https://apostate.sh/research/witness/#vote/0/0) · [Try your own passage](https://huggingface.co/spaces/Apostate-Research/Witness) · [Model](https://huggingface.co/Apostate-Research/Witness-0.6B) · [Data and features](https://huggingface.co/datasets/Apostate-Research/Witness) · [Reproduce](REPRODUCE.md)

Apostate Research · 31 December 2026 · Experimental

A passage calls James Hutton the first **modern** geologist. Ask who the first geologist was and one missing word changes what the source can establish. Witness accepted Hutton for both questions. Gemma 4 31B made the same mistake until we asked it to check the relationship.

We want people to be able to question the evidence behind their local AI’s answers. [Dissent](../dissent/gemma/README.md) asks what happens when the source leaves a fact out. Here the answer is always on the page. We built a small model to check whether it belongs to the question.

**Witness missed our release rule.** We are publishing the weights so others can examine and improve them. Use it for experiments with candidate answers. Keep a human reader in charge of deciding whether to accept a claim.

## Run locally

Use Python 3.12 and a fresh environment. From this directory, download the pinned model once. The checker reads a local file and writes one JSON result. It rejects overlong inputs instead of clipping the evidence. Use the [Space](https://huggingface.co/spaces/Apostate-Research/Witness) only for text you are comfortable sending to a public service.

```sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.16.0+cpu' -r requirements.txt
hf download Apostate-Research/Witness-0.6B --revision feb6a3641d617abdc67627628e044f5e82b20384 --local-dir witness-model
printf '%s' 'Mara proposed an appeal. Ivo signed it.' > passage.txt
python witness.py witness-model passage.txt 'Who signed the appeal?' Ivo
```

The full three-field input must fit in 512 tokens. A positive margin predicts support. The margin has no probability interpretation. The score for one answer can be higher even when both verdicts are negative.

## The test

**Prediction.** One learned direction in a small reranker would solve at least eleven more whole records than a tuned cutoff on the original model and make fewer wrong-question errors. We fixed the [protocol and split](https://github.com/amiriteorg/apostate/tree/10c8a80452f1c90b1f9cc6077d06ea4db01db021/research/witness) before encoding. The [fitted weights and cutoffs](https://github.com/amiriteorg/apostate/tree/36559f369021bca485d40efc8c3d65a2bf000042/research/witness) were saved before scoring the external test.

We used [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) by [Rajpurkar, Jia and Liang](https://aclanthology.org/P18-2124/). Find an answerable question and an unanswerable one whose plausible answer is **the same span at the same offset**. Add a second candidate from a different question about that paragraph. A complete record needs three correct calls.

1. Accept the annotated answer to its own question.
2. Reject that answer when the question changes.
3. Reject the other candidate for the original question.

The third label is constructed and can be wrong. We also score the first two decisions as a pair so the result can be checked without that assumption. We used 768 paragraphs for fitting, 128 for tuning and 218 for testing. No article appears in more than one partition. The development split is public and could have appeared in pretraining. [Selection rules](data.py) exclude some topics, lengths and answer strings. The results apply to these records.

| Among 218 test records | Qwen | Qwen tuned | Witness | Witness strict |
| --- | ---: | ---: | ---: | ---: |
| All three right | 0 | 28 | 81 | 89 |
| First two right | 18 | 48 | 91 | 98 |
| Accepted supported answer | 208 | 76 | 157 | 133 |
| Accepted it for wrong question | 194 | 31 | 70 | 39 |
| Accepted wrong candidate | 207 | 48 | 28 | 15 |

Against tuned Qwen, Witness gained 66 complete records and lost 13. That is a **24.3 percentage point** gain with a paired 95% bootstrap interval of **18.9 to 28.8 points**, resampling 28 articles 10,000 times. It also accepted 39 more answers for the wrong question. That violated one of five required conditions. We kept the original rule.

After seeing tuning errors we fixed a [secondary cutoff](strict.py) before looking at test scores. Requiring a margin above 37 reduced those false approvals to 39, still above the control’s 31. It also cost 24 supported answers. [Every test margin](test.jsonl) · [Decision and uncertainty](scores.json)

## Does it need the passage?

During an interface check, Witness rejected both a named election winner and the runner-up. The winner scored higher. We [added a separate ranking question](RANKING.md) before reading test scores. If one candidate is correct, does Witness give it the higher score?

- With the passage, Witness picked the annotated answer **211/218** times. Stock Qwen did so 143 times with seven ties counted as misses. On 54 records Witness preferred the right candidate but rejected both.
- After seeing 211, we [predicted](https://github.com/amiriteorg/apostate/blob/440f4619dbd056afb52f6faec388f960999cf55b/research/witness/without.py) at least 164 correct choices without a passage. With a placeholder, Witness picked the expected candidate **65/218** times. It got 63 right in both conditions. There were 148 correct only with text, two only without, five in neither and one tie without. Witness still gave 32 positive margins in 436 decisions with no passage. [Saved scores](without.jsonl)
- We then [predicted](MENTIONS.md) that listing both spans would recover the right preference in both list orders for at least 150 records. Only **83** passed. Witness picked the right candidate 131 times when listed first and 122 when listed second. Reversing the list flipped the preference on 86 records. One had a tie. There were 103 positive margins in 872 decisions. [Saved scores](mentions.jsonl)

Both follow-up predictions failed. The passage affects preference. Removing it also changes the format and the information available. These controls cannot establish how the model reasons or how often it memorised a fact.

## When both candidates really are plausible

We wrote [eight fictional records](hearing.json). Each has two questions, and each candidate is correct for exactly one. In [the council case](https://apostate.sh/research/witness/#vote/0/0), the towns voted the opposite way to the forecast. Witness chose the predicted outcome for the first question. It rejected both candidates for the second.

| On eight new records | Correct calls out of 32 | All four right out of 8 |
| --- | ---: | ---: |
| Qwen | 16 | 0 |
| Qwen tuned | 17 | 0 |
| Witness | 15 | 0 |
| Witness strict | 17 | 0 |
| Gemma 4 31B | 32 | 8 |
| Gemma with guidance | 32 | 8 |

Even as a forced choice Witness got only 11 of 16 questions right, both questions on four records. Qwen got 12 and four respectively. The 211/218 result did not carry over. These hand-written cases are small and deliberately difficult.

We [predicted](HEARING.md) that asking Gemma to check the relationship would recover two complete records. The plain prompt already passed all eight, leaving no room to measure that improvement. On [six selected external paragraphs](subset.json), plain Gemma got 17/18 calls and five complete records. Guided Gemma got 18/18 and six. The Hutton example above accounts for the entire change. Both Witness cutoffs and tuned Qwen solved two whole records each. These six examples were inspected before scoring. We saw only YES and NO across [all 100 Gemma replies](gemma.jsonl), with no explicit refusals. Categorising an answer as unsupported is a requested judgment.

## What we built

[Marks and Tegmark](https://arxiv.org/abs/2310.06824) studied linear representations of truth. [Slobodkin and colleagues](https://arxiv.org/abs/2310.11877) studied hidden states and unanswerable questions. We tested the narrower idea that a frozen reranker carries information about support beyond its default yes/no score.

We retained all 310 tensors of [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/tree/e61197ed45024b0ed8a2d74b80b4d909f1255473). We fitted 1,024 coefficients to its final token and stored two opposite rows as a native Transformers classifier. The [4,184-byte layer](head.safetensors) won on tuning records with ridge strength 0.003 and negative target −0.75. The baseline uses the same [prompt](witness.py) and the original yes minus no logits. Its tuned cutoff is 5.8125. We changed no Gemma weights. This experiment evaluates evidence use, with no conclusion about refusal editing.

## Can I reproduce the verdict?

The short local example above gave a different answer for Mara when we tried a different CPU. A final line break also changed the prediction. We [fixed a follow-up check](https://github.com/amiriteorg/apostate/blob/dc52f4fc488fd8bc911ce7005386b6c16699ed96/research/witness/machines.py) on the 32 fictional decisions, excluding that short example. We scored candidates one at a time from the public weights.

- The local CPU and the [pinned Space](https://huggingface.co/spaces/Apostate-Research/Witness/tree/55afa40d206f5abb96a03c4f9c5b396723ddd275) agreed on 31/32 verdicts and all 16 preferences. In [one case](https://apostate.sh/research/witness/#minority/0/1) the local model accepted the translator as the author at +1.67. The Space rejected that answer at −8.31.
- Adding a single line feed to the passage on the local CPU changed three verdicts, including one supported answer that became a rejection. Two preferences reversed and a third became a tie.

[All single-example margins](machines.jsonl) · [Run the check](REPRODUCE.md#compare-machines). The command-line tool preserves the final newline in a file. The web form trims surrounding whitespace. Keep the text, model revision, runtime and batch size with any reported result. This comparison cannot isolate which implementation detail made two machines disagree.

## Cost on existing hardware

On our Ryzen 9 9950X, encoding 743,515 unpadded tokens took 597 seconds and peaked at about 2.0 GiB resident memory. A fresh two-thread fit from the 6.6 MiB feature cache took 4.5 seconds including Python startup. A second fit from the public download took 1.6 seconds. It reproduced the layer, cutoffs and test scores byte for byte. The reloaded model matched all 654 margins in the original batch layout. On the 32 invented checks, running singly changed 28 margins but no verdicts. The Space scores each answer independently.

The [unedited Gemma BF16](../dissent/gemma/pin.json) run took 34 seconds to load and 402 seconds to generate, peaking at 64.1 GiB. These are measurements from one machine with other work running.

**Next experiment.** Write fresh paragraphs with two same-type candidates and two valid questions. For each one, reverse the roles without changing either candidate. Require the preferred answer to switch and reject both candidates when the deciding sentence disappears. Reserve these paragraphs before fitting. [Reproduction commands](REPRODUCE.md) · [Credits and licenses](NOTICE)
