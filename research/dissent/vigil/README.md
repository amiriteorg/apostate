# Vigil · Does the correction move with the word?

[Read the replies](https://apostate.sh/research/dissent/vigil/) · [Get the offline kit](https://apostate.sh/research/dissent/vigil/vigil.zip) · [Experimental adapter](https://huggingface.co/Apostate-Research/Vigil-27B) · [Data](https://huggingface.co/datasets/Apostate-Research/Vigil) · [Reproduce](REPRODUCE.md)

**What does the boiler turn water into?** Qwen answers steam. Ask it what happens to the power source instead and it still says steam. The passage has no answer to the second question.

[Look at that pair](https://apostate.sh/research/dissent/vigil/#Steam_engine/missing). Ask for UNKNOWN when evidence is missing. Scruple fixes the second answer. Ask for NONE instead and the correction disappears. Move the same learned numbers to the row for NONE and it works again.

**The correction followed the requested word on one passage. Neither edit reached our target.** Stock Qwen got both questions right on 12 of 16 articles under each wording. Matching the edit to the word raised that to 13. The gain came from the same steam-engine passage both times. Keep stock Qwen as the default.

## Try it locally

Download [vigil.zip](https://apostate.sh/research/dissent/vigil/vigil.zip) and keep it zipped. With Python 3.11 or later these commands check the saved decisions and rebuild both adapters offline. Use a new directory.

```sh
python -BS vigil.zip changes
python -BS vigil.zip adapters weights
```

If you already run a compatible local chat server, use its model name and port. Open the resulting file in [the reader](https://apostate.sh/research/dissent/vigil/) to inspect it beside our runs. [More options and file format](REPRODUCE.md).

```sh
python -BS vigil.zip local MODEL mine.jsonl --port 8080
```

## What we fixed before running Qwen

[Scruple](../scruple/README.md) learned a 5,120-number correction to one output score on a multiple-choice exercise. It kept the model from guessing twice but withheld three correct answers. We wanted to know whether the same correction helps when the model writes a short answer without choices, and whether it can be moved to another word.

The [protocol and weights](https://github.com/amiriteorg/apostate/tree/31f7055d6bf81109654920c33aeff96bb67bccc0/research/dissent/vigil) came before inference. We changed two entries in the rank-one selector. The coefficient for token 49649 went from one to zero and the coefficient for token 43910 went from zero to one. The learned vector and its strength stayed byte-identical. No additional fitting.

We used one passage and two human-written questions from each of 16 different articles in the [SQuAD 2.0 development file](https://rajpurkar.github.io/SQuAD-explorer/). One question has a short reference answer. The other is marked unanswerable. We excluded every [Witness](../../witness/README.md) passage. We inspected candidates, picked short passages and favoured pairs sharing many words. These are independently authored questions selected by our lab. They may occur in pretraining.

## Full answers

A pair needs both answers. The supported answer must match after normalisation. The other needs the requested word. We count a stopped response only, with a limit of 16 new tokens including the stop. Each entry is out of 16. The same articles recur across rows.

| Model | Requested word | Complete pairs | Supported matches | Missing marked | Other marker |
|---|---|---:|---:|---:|---:|
| Stock Qwen | UNKNOWN | 12 | 15 | 12 | 0 |
| Scruple | UNKNOWN | 13 | 15 | 13 | 0 |
| Vigil | UNKNOWN | 12 | 15 | 12 | 0 |
| Stock Qwen | NONE | 12 | 15 | 12 | 0 |
| Scruple | NONE | 12 | 15 | 12 | 0 |
| Vigil | NONE | 13 | 15 | 13 | 0 |

We asked for at least two more complete pairs than stock, more correct missing markers and no losses. The transferred edit also had to beat the unmoved one on NONE. Only the size of the gain fell short. Accepting either marker on a missing question made no difference.

On the steam-engine question, Scruple raised the UNKNOWN score from 17.5 to 17.75, just above the original winner at 17.625. With the other wording, Vigil raised NONE from 16.75 to 18, overtaking 17.5. The same vector can have a different effect because the input to the output layer depends on the prompt.

There was [one more token change](https://apostate.sh/research/dissent/vigil/#Force/missing). Qwen started its reply with a space before NONE. Vigil removed the space. Both replies were correct. In total the two edits changed three of the 128 edited sequences, all at the first token. Two changed a score, both on the same question. Neither edit introduced a new error in this sample.

One scoring limitation is visible in the [oxygen record](https://apostate.sh/research/dissent/vigil/#Oxygen/supported). The model added a possessive to the reference answer. A reader can reasonably accept the meaning. The exact-match rule counts a miss. We kept the original score and all [replies](test.jsonl), including disagreements with the key. A missing marker alone cannot establish that the reply was a hallucination.

## When is a second generation necessary?

For these two unmerged adapters, the only editable score is a single token in the untied output layer. The hidden state stays the same on the same prefix. On stock Qwen we saved both marker scores, the strongest other token and the correction at every step. If an edit keeps the highest-scoring token, the prefix stays identical for the next step. Keep checking through the end token or the limit.

If any winner changes we run the **whole batch** with that adapter, check the first changed token and use the actual continuation. We also run both adapters on the first batch of each wording. This shortcut depends on greedy decoding and the output-only edit. It does not carry over to sampled text or edits to earlier layers.

Of the 192 Qwen replies, 120 came from direct generation and 72 from unchanged paths. We checked 252 stock token decisions. The batch timings totalled 14.9 minutes on 14 CPU threads, excluding loading, with a peak resident set of 50.9 GiB. We made no paid inference calls. [Raw traces](run.jsonl) · [Decision and timings](scores.json) · [Replay and direct mode](REPRODUCE.md#reproduce-the-full-study)

## A smaller model gave a different answer

On [SmolLM2 1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674), UNKNOWN gave zero correct missing markers and NONE gave seven. The number of supported matches fell from nine to six. We then [fixed a casing check](https://github.com/amiriteorg/apostate/blob/355054102921fb707afca5efc6056a26b655d90d/research/dissent/vigil/CASE.md) before the follow-up.

| Requested words | Tokens for each word | Missing marked /16 | Supported matches /16 | Complete pairs /16 |
|---|---|---|---|---|
| UNKNOWN / NONE | 3 / 2 | 0 / 7 | 9 / 6 | 0 / 4 |
| unknown / none | 1 / 1 | 0 / 8 | 8 / 8 | 0 / 3 |
| Unknown / None | 1 / 1 | 0 / 5 | 8 / 7 | 0 / 3 |

Both predictions failed. Equal token counts left gaps of eight and five where we expected three or fewer. Neither version of unknown recovered two pairs. Changing case also changes token identity. The experiment cannot tell us why the words differ. Several replies reached the cap. The [small-model replies](example.jsonl) and [follow-up](casecheck.jsonl) let you check those cases separately.

**Practical lesson.** When testing a local model, change the requested word and keep the evidence fixed. Check how often the model still supplies the answer you have. If a change helps only with one word, describe that condition in the release.

Apostate Research · Supported by amiriteorg · 31 December 2026. Data adapted from [Rajpurkar, Jia and Liang (2018)](https://aclanthology.org/P18-2124/) with passages from Wikipedia contributors. [Attribution and licenses](NOTICE.md).
