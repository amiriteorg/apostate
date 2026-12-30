# Who is Ray?

In [the last test](../names/README.md), a correction helped Qwen3 4B recognize conflicts only under the name beside the fact. Does practice that requires following a second name help the model use the right person's fact?

## Freeze before fitting

Publish this plan, [the 24 new topics](cases.json), [generator](../../links.py), [token fingerprints](inputs.json) and [fit](../../name_edit.py) before training. Use 96 examples per fit, the same base checkpoints, the same four practice batches and [the same ridge regression](../names/PROTOCOL.md). Fit on Ryzen. Record fingerprints of all vectors before evaluation. No selection using test results.

* **Original** has no edit.
* **Plain** reuses the saved single-name fit from the last experiment.
* **Listed** adds a second name to each practice record and asks about the original name.
* **Alias** uses the same records as Listed and asks about the other name. This changes exactly one token per example and keeps the answer key. The two new fits use 10,660 prompt tokens each on 4B and 11,044 on 1.7B. Plain uses shorter prompts.

## Move one name

Ada uses locker 7. Ian uses locker 3. Does Ray use locker 7? First Ray is Ada, then Ray is Ian. Only one token in the record changes. The claim stays fixed.

Reserve 24 names and 24 topics outside practice. Each topic contains six pairs. Three require changing the answer (YES/NO, YES/UNKNOWN, NO/UNKNOWN). Three require keeping it (both YES, both NO, both UNKNOWN). These include different people sharing a label and people missing from the list. Vary name order, entry order and answer direction. Rotate conditions so each batch has eight of each key. Score both answers together. A change alone earns no credit. Count all 12 right per topic separately. The pairs within a topic are related.

Use the same 48 unrelated checks as before. Run 336 questions in batches of 24, greedy bfloat16, six CPU threads, 12 generated tokens and the default short-answer template. Run Original, Plain, Listed, Alias, remove Alias and reload Alias. Each edit changes only the first-step score for NO. Count exact trimmed answers only. Cutoffs fail. Save token IDs and require identical full replies on removal and reload. Recheck original and Plain control replies against the earlier run.

## Decision

For each 4B machine require Alias to get **more of the 72 change pairs fully correct than each of Original, Plain and Listed**, without reducing the number of correct same-answer pairs relative to any of them. Report the exact pair gains and losses against each. Also require at least one fully correct topic, no individual or control loss relative to Original, no new invalid reply or definite guess on an unknown, and all replay checks. Report overlap of new correct change pairs against Listed on both machines. Require at least one shared gain. Both machines must pass. These are repeated measurements of one checkpoint. A separate 1.7B fit is exploratory.

Publish the evidence even on failure. Keep rejected vectors local. This tests a specific fit and a small set of statements about one exclusive label per person.
