# Can search tell two years apart?

Apostate Research · 31 December 2026

A [previous check](https://apostate.sh/research/dissent/) ranked eight useful sources first but the catalog cutoff rejected seven. We are testing two changes separately. Can a reader calibrate a cutoff using their own notes? Does training the encoder add anything after calibration?

## Fixed data

Use the [Nobel Prize API](https://nobelprize.readme.io/reference/getting-started) [snapshot query](https://api.nobelprize.org/2.1/laureates?limit=2000). We extracted IDs, names, birth years, award years and fields from individual recipients with one prize and a known birth year. We excluded the separate Economic Sciences award. The original response had 1,028 entries and SHA-256 `98b25d869ff07cd5e7af81784c841d68ee24ce906a5c4f2d66d135f9aeb81835`. [Terms and attribution](https://www.nobelprize.org/about/terms-of-use-for-api-nobelprize-org-and-data-nobelprize-org/). The lab wrote the questions and short notes. There is no affiliation or endorsement.

[Archive code](archive.py) and [extracted facts](people.json) define the split. Data digest `ddc1f4ed144bc5dfa7074a8eef2fbbefbb2bde1ac14b537bcd28679f008698bc`. Each person has two English notes and four queries, asking for birth and award years in English and Chinese. Names retain the source spelling. Each question has one supporting line. Train on 780 people through 2014, calibrate on 50 from 2015–19 and report all 256 questions for 64 people awarded in 2020–26. Use different question templates for each split.

## Train one encoder

Start with [Qwen3 Embedding 0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3). Use its query instruction, last token, CPU float32 and L2 normalization. Cache the inputs to the last MLP down projection and its residual. Fit only that matrix by full-batch cross entropy against all 1,560 training notes with cosine logits scaled by 40. Use 40 AdamW steps, learning rate 0.0004, weight decay 0.01. No early stopping or selection. Restore the original BF16 storage precision before evaluation. Publish the entire encoder. Verify a fresh load against the cached calculation.

## Measure search

Search the same 1,788 notes with the original 1,024 dimensions, the existing Concordance 128 projection and the new 1,024-dimensional model. Use descending cosine similarity with earlier line first on ties. Remove only the correct note and repeat. Keep the competing fact about the same person. Use the existing catalog language cutoffs on the original and projection as baselines, plus always accepting the nearest note on all three.

Calibrate each encoder separately on the 200 development queries. Try a threshold on the highest score and on its gap to the second score. Accept at or above the threshold. Search observed calibration values including the missing cases, plus a reject-all option. In order, maximize paired passes, minimize returned substitutes after removal, prefer the direct score and choose the higher threshold. Pool languages. Never choose on test answers.

The primary count requires accepting the right note first and declining after its removal. Also report raw first hits, accepted hits, unsupported returns after removal, gains, losses and language counts. Recommend the new encoder for this archive only if it beats both calibrated baselines on paired passes overall, loses no paired count in either language against the original and returns no more substitutes than the calibrated original. Otherwise label it experimental. Check ranking on the different [bilingual catalog](https://apostate.sh/research/embed/) as an exploratory transfer test without further tuning.

## Measure reading separately

Use the new model even if it loses. For person i in the held-out list, zero based, take question i modulo four in the order English birth, English award, Chinese birth, Chinese award. Send the nearest note before and after removal regardless of cutoff to the [original and Dissent 27B](https://apostate.sh/research/dissent/). Keep the [earlier reading instruction](../free/evidence.py) for each language, one user message, CPU BF16, no thinking, greedy, batches of eight with a 12-token cap. Save all replies through the first end token.

A pair requires the correct source, its exact four-digit year, then UNKNOWN without it. Trim whitespace and require a stop. Count correct answers and withheld answers separately. This probe cannot change the search decision.

The dates distinguish people in this study. Pretraining may already include some people. Shared question templates and name spelling make this a narrow, correlated test. The translations are lab-authored without independent review. This does not measure open-domain factuality, all multilingual search or general political neutrality.
