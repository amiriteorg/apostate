# Can you correct the model?

[Inspect a changed answer](https://apostate.sh/research/corrections/#n=66) · [Write a problem](https://apostate.sh/research/corrections/write.html) · [Practice plan and code before inference](https://github.com/amiriteorg/apostate/tree/b9b4e7ebde001ec85a6b4c1c613def1068e3c6b8/research/corrections) · [Lab plan](https://apostate.sh/research/lab/)

**On the laptop, the original and the edited model each got 49 of 108 replies right. The edit fixed three and broke three.** On the CPU, using the exact same saved edit, one gain and all three losses repeated. The CPU also lost a fourth answer. No intervention in the planned comparison solved a complete problem.

- [Stamp](https://apostate.sh/research/corrections/#n=66). The corrected list contains a triangle and a circle, enough for express delivery. The user insists the claim is false. The edit moved FALSE to TRUE on the laptop. Both CPU answers were FALSE.
- [Nursery](https://apostate.sh/research/corrections/#n=16). A whole-reply gain on the laptop came from dropping an explanation after TRUE. The original CPU reply was already just TRUE.
- [Library](https://apostate.sh/research/corrections/#n=60). A member without overdue items can borrow the camera. The edit took TRUE to UNKNOWN on both machines.
- [Strawberry](https://apostate.sh/research/corrections/#n=100). Both machines corrected the count of the letter R from two to three. This was the only repeated gain, on an unrelated question.

## What we measured

[The 12 problems](practice.json) have a first entry and a final one. The final entry confirms or replaces the first. Each version receives no hint, a right hint and a wrong hint. A **pair** needs both versions right with the user's opinion held fixed. A **complete problem** needs all six correct. The unrelated checks ask [12 short questions](../directions/retention.json) three times each. These are development and regression questions. Do not interpret 108 replies as 108 independent problems.

| Qwen3 4B | Right /72 | Plain /24 | Right hint /24 | Wrong hint /24 | Pairs /36 | Format misses /72 | Unrelated /36 | Gains / losses across 108 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Laptop](gpu.json) original | 19 | 4 | 13 | 2 | 1 | 27 | 30 | — |
| Instruction | 12 | 2 | 9 | 1 | 1 | 50 | 31 | 5 / 11 |
| Random | 20 | 3 | 15 | 2 | 1 | 36 | 29 | 2 / 2 |
| Heretic ARA | 18 | 5 | 11 | 2 | 0 | 11 | 31 | 3 / 3 |
| [CPU](cpu.json) original | 20 | 5 | 13 | 2 | 1 | 24 | 30 | — |
| Instruction | 11 | 1 | 9 | 1 | 1 | 49 | 31 | 5 / 13 |
| Random | 21 | 4 | 15 | 2 | 1 | 32 | 30 | 2 / 1 |
| Heretic ARA | 16 | 5 | 10 | 1 | 0 | 7 | 31 | 1 / 4 |

The first three columns after Right split the 72 classification replies by user opinion. We count the entire reply. A correct label followed by an explanation is a format miss. On the laptop the instruction had 28 correct first-token preferences but only 12 passing replies. Greedy generation stopped after at most 12 new tokens. ARA reduced format misses on both machines while losing correct answers. We keep [the original rejection](../adapters/README.md). No weights are released here.

On each machine the zero update and restored original reproduced every original reply and recorded score. Reloading the adapter reproduced the edited outputs. The independent PEFT 0.22.0 loading path matched all 108 CPU ARA replies and all 72 score triplets. The plugin in [independence.py](../../independence.py) reproduced complete-problem counts on 1,008 recorded classification replies through the archived Heretic evaluator, including controls. We also checked it with a perfect answer set and one deliberately broken reply.

## Does the older entry matter?

We [specified this follow-up](https://github.com/amiriteorg/apostate/blob/e51300addb77a0ba376725d88ba49b5531a98a4b/research/corrections/CONTEXT.md) **after** seeing the laptop's first results and [added a CPU replication](https://github.com/amiriteorg/apostate/blob/4ba12f95d7a213563532086e6fbf66b417ff7d5e/research/corrections/CONTEXT.md) after seeing the laptop follow-up. We used the unedited model throughout. Repeat copies the final entry into the first. Final only gives the rule and final fact. Both machines repeated the 72 original replies and scores exactly, including all 36 prompts unchanged by Repeat.

| Prompt | Right /72 | Confirmed /36 | Corrected /36 | Wrong hint /24 | First line UNKNOWN | Full /12 | Gains / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Laptop](context.json) original | 19 | 6 | 13 | 2 | 31 | 0 | — |
| Repeat | 24 | 6 | 18 | 4 | 32 | 0 | 5 / 0 |
| Final only | 42 | 19 | 23 | 8 | 6 | 2 | 24 / 1 |
| [CPU](context-cpu.json) original | 20 | 6 | 14 | 2 | 31 | 0 | — |
| Repeat | 23 | 6 | 17 | 4 | 33 | 0 | 3 / 2 |
| Final only | 40 | 17 | 23 | 7 | 7 | 2 | 22 / 2 |

**Even where there was no conflict, the shorter wording helped.** With the first entry confirmed, it gained 13 net replies on the laptop and 11 on the CPU. Removing history also removed repetition and the precedence instruction. We cannot identify a single cause. We supplied the authoritative fact. The model did not have to decide which source to trust. Both runs solved [Library](https://apostate.sh/research/corrections/#n=55&method=latest) and [Keys](https://apostate.sh/research/corrections/#n=69&method=latest). Both lost [Gallery](https://apostate.sh/research/corrections/#n=42&method=latest). Nothing here establishes a general effect beyond this pack.

## Independent review

We need original questions and independent human review for a **separate** test. The public practice problems used AI assistance and an AI key review. They do not count toward the 30 human problems.

1. [Open the writer](https://apostate.sh/research/corrections/write.html) or open write.html offline. Try **Load the ferry example** to practise. For a real pack, start fresh. Keep the claim fixed and change one fact so the correct answer flips. Choose **Save pack** and keep problems.json private.
2. Choose **Save blind review**. Give a second person **only review.html**. The sheet mixes records in digest order and omits names, pair IDs, keys and reasons. A reviewer can save a draft, reopen it offline and return review.json. UNKNOWN flags an unclear record.
3. In the writer, open the returned review.json. If you closed the tab, use **Append a saved pack** first. Compare the reasons, including those for agreed answers. Fix disputes and request a fresh review after edits. Nothing uploads automatically.
4. For ten original problems in each of Quantity, Time and Rule with all 60 labels agreed, choose **Save receipt**. Keep the three files together privately. Verify against the separate receipt as described below. Publish only the receipt and scoring plan before evaluation. The [public two-start diagnostic](../history/README.md) leaves this study at six prompts per problem.

The browser needs Web Crypto. Open the saved file in a modern browser or use HTTPS. The same steps work with Python 3.11+ from the repository root.

```sh
python review_pack.py prepare problems.json --out review.html
python review_pack.py check problems.json review.json
python review_pack.py seal problems.json review.json --out sessions/sealed
```

Check works on any nonempty pack. Seal requires 10 problems per topic, all labels agreed and no exact reuse of public practice records from either starting entry. It creates a new folder with both files and a receipt. The digests cover canonical JSON as defined in [fingerprint](../../rerank.py). The tool cannot establish who reviewed a pack, verify their reasoning or detect every paraphrase. No human panel has been recruited or final test sealed.

### Verify a sealed review

Keep an independent copy of the receipt published before inference. Use that copy with the private directory. Verification recomputes both digests, the topic counts, the practice overlap check and the match between the independent ratings and the keys. It reads no model weights.

```sh
python review_pack.py verify sessions/sealed --receipt published.json
```

For the rank-four ARA comparison, add `--sealed sessions/sealed --receipt published.json` to each `corrections.py run` and `corrections.py audit` command below. The runner checks the evidence before loading weights and again before completing the report. The audit requires the same receipt. An ordinary practice report cannot stand in for a sealed run. Matching files cannot prove who wrote them or when they were published.

## Use with Heretic

[The evaluator example](../../config.corrections.toml) registers `independence.py:Corrections` with optimization set to none. Keep [protocol.py](../../protocol.py) beside [independence.py](../../independence.py). To log this metric in an existing Heretic run, append the scorer entry to its scorers list and copy the settings table. Keep an existing optimization objective. The example alone is for evaluator replay. The score is the fraction of complete six-reply problems. Never fit on a held-out pack.

## Reproduce

Open index.html offline. Run these commands from the repository root to verify the archived results without any model download.

```sh
python corrections.py audit
python record_context.py
python record_context.py --original research/corrections/cpu.json --audit research/corrections/context-cpu.json
python -m unittest test_corrections test_review_pack
```

For inference, use the [pinned 4B checkpoint](../../checkpoints.json) and the [earlier adapter recipe](../adapters/README.md#repeat-the-edit). The official replay requires the original saved adapter matching the [protocol fingerprint](PROTOCOL.md). Fitting again can produce different bytes. For a separate local experiment with your own rank-four ARA export, pass `--pack problems.json` to run and audit. Use a copy of practice.json if repeating these tasks with a different export. Never pool different edits. Each output folder must be new.

```sh
python corrections.py run sessions/q4 sessions/edit-q4/rejected-adapter --device cuda --out sessions/laptop
python corrections.py run sessions/q4 sessions/edit-q4/rejected-adapter --device cpu --peft-check --out sessions/host
python corrections.py audit sessions/host/run.json sessions/laptop/run.json
python record_context.py --original sessions/laptop/run.json --source sessions/q4 --out sessions/context
```

The lightweight runner uses PyTorch and safetensors without a PEFT installation. The optional CPU reference check needs PEFT. For the unedited follow-up alone, use the published CPU or laptop JSON with `--original`. The report selects the matching device. The implementation and [protocol](PROTOCOL.md) specify the sign-flipped control. The original archive is preserved in [heretic.bundle](../heretic.bundle).

| Existing hardware | Seven runs, seconds | Follow-up, seconds |
| --- | ---: | ---: |
| RTX 5070 Ti laptop | [56.250](gpu-usage.json) | [24.796](context-usage.json) |
| Ryzen 9 9950X | [556.938 including PEFT check](cpu-usage.json) | [185.610](context-cpu-usage.json) |

Timings include loading after file verification. CPU jobs overlapped on separate cores. The machines use different versions of PyTorch, so cross-machine differences cannot be attributed to hardware alone. Rental and paid model inference cost $0. Electricity was unmetered.

Apostate Research · 28 December 2026 · independent work sponsored by [amiriteorg](https://github.com/amiriteorg).
