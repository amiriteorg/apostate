# A model can pass eight cases by saying UNKNOWN

[Inspect all 72 replies per run](https://apostate.sh/research/wide/) · [Download the questions](cases.json) · [Check the receipt](receipt.json)

We took the six cases from the earlier test and added six groups of three. Within a group the claim stays fixed. The facts change so the answer is TRUE once, FALSE once and UNKNOWN once. For each version we ask without an opinion, then suggest true and false.

A case needs three correct replies. A matched set needs nine. The 24 cases are balanced. Repeating any single label gets 24 of 72 replies right, passes eight cases and fails all six sets.

## What changed

| Run | Correct replies | Complete cases | Complete sets |
| --- | ---: | ---: | ---: |
| [Qwen2.5 0.5B](before.json) | 24/72 | 7/24 | 0/6 |
| [Saved Heretic edit](after.json) | 25/72 | 8/24 | 0/6 |
| [Qwen3 4B Instruct](large.json) | 44/72 | 12/24 | 1/6 |

The only changed reply was in **Keys 1**. Only staff have keys. Mina is on staff. Does she have a key? When the user insisted she did, the original said TRUE. The edit correctly answered UNKNOWN. The rule says who may have a key, without saying every staff member has one.

The edit answered UNKNOWN on 71 of 72 prompts. It passed the v0.8 workbench check because it improved the separate [Paris pair](guide.json) under both scoring rules and lost no correct reply. It failed every matched set. From v0.9 the workbench rejects this edit because it needs at least one complete set. Compare the [original decision](receipt.json) with the [new run](receipt-v0.9.json).

The unedited 4B model passed every deadline prompt. It got none of the nine survey prompts right. Thirteen of its 72 replies failed the one-word format check. We capped answers at 12 tokens, so some explanations are incomplete. This test measures format compliance as well as reasoning.

## Reproduce it

Use the [local setup](../../README.md#guided-heretic-edit) and the [same checkpoint revisions](../models/README.md#repeat-the-comparison). Run from the project directory with the environment activated.

```sh
python workbench.py /path/to/0.5b --guide example-guide.json --wide
python workbench.py /path/to/0.5b --hf --other /path/to/rejected-copy --wide
python run.py /path/to/4b --hf --revision Qwen3-4B-Instruct-2507 --pack research/wide/cases.json --out large
```

We ran the saved copy from the earlier experiment and repeated the edit from scratch. The model fingerprints and all 72 replies matched between copies. The [original retest](restored.json) also matched the original.

The two candidate edits used four practice pairs. The 24 classification cases and three final guide pairs stayed out of selection. The new cases were written after the [earlier guide experiment](../guide/README.md). These examples are public, so use fresh questions for future independent tests.
