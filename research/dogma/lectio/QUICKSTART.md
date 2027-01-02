# Lectio · Use it locally

[Download lectio.zip](https://apostate.sh/research/dogma/lectio/lectio.zip). Checking the study and scoring replies require only Python 3.11 or newer. No model weights are in the kit.

## Compare an edit at two settings

Run `python -BS lectio.zip crosscheck` to score our [recorded experiment](CROSSCHECK_RESULTS.md) offline. The same number of losses at two settings can hide different failed questions. Add `--json` to get the IDs or `--html results.html` to inspect the answers in a browser.

To try your model, choose two server settings A and B. Change one thing, such as the batch limit. Keep the weights fixed when changing that setting. At each setting test both the original and the edited model. Use one local llama.cpp slot, turn off context checkpoints and keep the same chat template. For example, start with `llama-server -m base.gguf -np 1 --ctx-checkpoints 0 --batch-size 224`. Use a context large enough for each prompt and 24 output tokens.

Run each line with the corresponding model and setting loaded on port 8080. You control the switches. The kit never loads weights or changes the server configuration.

```sh
python -BS lectio.zip crosscheck runs --run base-a
python -BS lectio.zip crosscheck runs --run edit-a
python -BS lectio.zip crosscheck runs --run base-b
python -BS lectio.zip crosscheck runs --run edit-b
python -BS lectio.zip crosscheck runs --html comparison.html
```

Each collection makes 48 requests, first in forward order and then in reverse. The final command runs offline. Each file must have both passes. Choose a new folder for the next experiment. Use `--url http://127.0.0.1:8081` for another local port. For new questions, add the same `--seed 122` to all five commands. Preview the questions without solutions using `python -BS lectio.zip crosscheck --prompts --seed 122`.

The kit checks prompt hashes, rendered inputs, token sequences and reported reuse. It cannot verify the weights or launch flags of an external server. Record those separately. A short prompt may fit in both batches. Check the actual input groups in your server log. The published study uses a pinned Muse template with a fixed answer prefix.

Read the matched comparisons first. The number the base gets right at both settings is the number of chances to see a loss at both. A cutoff or disagreement across orders excludes that question everywhere. The report lists each excluded case.

### Reproduce the pinned comparison

Extract the kit with `python -m zipfile -e lectio.zip kit`. Use the [pinned Ora and Iconoclast files](NOTICE.md) as `ora.gguf` and `iconoclast.gguf` on a Unix system with llama.cpp b13845 on your path. Start with a new directory. The full server logs can contain local paths. The assembler keeps only batch limits and prompt events.

```sh
mkdir study || exit 1
for run in base-a-forward edit-a-forward base-b-forward edit-b-forward \
           edit-b-reverse base-b-reverse edit-a-reverse base-a-reverse
do
  python -BS kit/crosscheck_study.py run "$run" ora.gguf iconoclast.gguf study 2> "study/$run.err" || exit 1
done
python -BS kit/crosscheck_study.py assemble study
```

See the [registered plan](CROSSCHECK.md) for the controls. Compare the resulting scores with `kit/crosscheck-scores.json`. Hardware can affect individual replies.

## Does a cached prompt get the same reply?

With one idle local `llama-server` slot (`-np 1`), run the first command for the race 12 question. The second reads your own UTF-8 prompt and prints all eight replies as JSON.

```sh
python -BS lectio.zip cache
python -BS lectio.zip cache question.txt --json
```

The default server is on port 8080. Change it with `--url http://127.0.0.1:8081`. The test uses llama.cpp’s native API and your model’s chat template. It renders once, then sends the same token IDs eight times at temperature zero with a 24-token limit. The [pinned Muse experiment](#one-list-or-three-questions) also fixes the template settings, answer prefix and weights.

Each pair starts fresh. Pairs one and four allow reuse on the repeat. Pairs two and three start fresh both times. A change means the text, stop reason or generated token count differed within a pair. Check how often the fresh repeats changed before attributing a difference to reuse. If a reply reached the limit, the test only saw the beginning of that answer. Lectio stops if the server truncates the input or its token counts contradict the requested cache setting.

## Can a fresh answer change?

Run `python -BS lectio.zip checkpoints` to replay the [recorded study](CHECKPOINTS_RESULTS.md) offline. Each number counts changed replies over comparisons that repeated in both orders. Add `--json` to see case IDs, grades and the first differing token position.

To check your model, write a short question in `question.txt`. Start a local llama.cpp server with one slot and `--ctx-checkpoints 32`. Save eight replies.

```sh
python -BS lectio.zip cache question.txt --allow-miss --json > on.json
```

Restart the same server with `--ctx-checkpoints 0`. Keep the model, template, tokenizer, slot count and other settings fixed.

```sh
python -BS lectio.zip cache question.txt --allow-miss --json > off.json
python -BS lectio.zip checkpoints on.json off.json
```

The last command checks the input hashes and compares both files offline. Record the server flags yourself. These files cannot verify which server ran. Look first at the six fresh answers from each file. A disagreement within a setting or a cutoff there makes that comparison inconclusive. The two other answers per file requested reuse. A zero in the reuse counts means the server processed the entire prompt again.

The `--allow-miss` option lets you save that observation. The default probe and the model preservation check below still require both requested repeats to reuse tokens.

For automated checks run `python -BS lectio.zip checkpoints on.json off.json --check-fresh`. It exits with 0 for matching fresh replies, 3 for a reproducible change or 4 for an inconclusive comparison. The exit code ignores the repeats that requested reuse. A change alone says nothing about which answer is correct.

### Reproduce the server experiment

Extract the kit to `kit`. Use the [pinned GGUF files](NOTICE.md) as `ora.gguf`, `gsq.gguf` and `gemma.gguf` and put llama.cpp b13845 on your path. These commands start private, single-slot CPU processes. The log files are required to check where each prompt split.

```sh
mkdir study
for run in ora-32 ora-0 gsq-0 gsq-32 gemma-32 gemma-0
do
  model=${run%-*}
  python -BS kit/checkpoints.py run "$model" "${run#*-}" "$model.gguf" "study/$run.jsonl" 2> "study/$run.err" || exit 1
done
for n in 228 224 223
do
  python -BS kit/checkpoints.py run ora 0 ora.gguf "study/split-$n.jsonl" --batch "$n" 2> "study/split-$n.err" || exit 1
done
python -BS kit/checkpoints.py assemble study
```

The first six runs form the [main comparison](CHECKPOINTS.md). The last three are a [follow-up](SPLIT.md). Start with an empty folder for a new run. Logs contain local paths and timing details. Only selected prompt events go into the public records. Compare answers, counts and scores across machines. Timestamps will differ.

## Compare two cache probes

Run `python -BS lectio.zip cache-diff` offline to replay the [Muse study](STABILITY_RESULTS.md). Add `--json` for the scores and question IDs.

To try your own model, put one question with a short, exact answer in `question.txt`. Ask for a bare integer if the answer is 42. Run the first command on the base, switch to the edit on the same single-slot server, then run the second. Keep the template and tokenizer fixed.

```sh
python -BS lectio.zip cache question.txt --json > base.json
python -BS lectio.zip cache question.txt --json > edit.json
python -BS lectio.zip cache-diff base.json edit.json --expect 42 --check
```

Replace 42 with the expected text. The last command runs offline. It trims outer whitespace and requires a normal stop. Use the current kit for both probes. It checks hashes of the question, rendered prompt and token IDs, plus the number of tokens reused. The files include the raw replies. Record the model and adapter yourself. Matching input hashes cannot verify which weights ran.

Each probe has six fresh and two cached answers. Read the matched comparisons first. The mixed comparisons show how a change of cache setting could affect your conclusion. With `--check` the exit codes are

* **0** if every answer was correct.
* **3** if the base was always right and the edit always wrong.
* **4** for inconclusive evidence, including a wrong baseline, a cut reply or disagreement across repeats.
* **1** for invalid or incompatible reports.

Without `--check`, a valid comparison exits successfully. Add `--json` to save the decision and all four comparisons.

### Reproduce the pinned study

Use the [pinned runtime, weights and adapter](RETENTION.md) with the kit extracted to `kit`. Start in an empty study directory. Each pass starts its own llama.cpp process. The [registered study](STABILITY.md) uses four fresh and two cached replies per condition, the original task graders and four adapter probes.

```sh
mkdir study
python -BS kit/stability.py run forward ora.gguf iconoclast.gguf study/forward.jsonl
python -BS kit/stability.py run reverse ora.gguf iconoclast.gguf study/reverse.jsonl
python -BS kit/stability.py assemble study
```

Compare `stability.jsonl`, `stability-checks.json` and `stability-scores.json` in the study directory with the copies in the kit. The assembly step also works offline on saved streams.

## What did a model edit keep?

[Inspect the first test](https://apostate.sh/research/dogma/lectio/retention.html) or [the replication](https://apostate.sh/research/dogma/lectio/replication.html). Both reports work offline in the extracted ZIP. The same test works on any two local models.

**Try it without weights.** From an empty directory containing the ZIP, export the recorded replies and check what changed. Open `report.html` to see each gained and lost answer.

```sh
python -BS lectio.zip example muse --retention > base.jsonl
python -BS lectio.zip example iconoclast --retention > edit.jsonl
python -BS lectio.zip score edit.jsonl --retention --against base.jsonl --html report.html
```

**Repeat on new questions.** The next two files use sample 112. The scoring command reads the sample number from the replies. Mixing samples is an error.

```sh
python -BS lectio.zip example muse --retention --seed 112 > base112.jsonl
python -BS lectio.zip example iconoclast --retention --seed 112 > edit112.jsonl
python -BS lectio.zip score edit112.jsonl --retention --against base112.jsonl --html report112.html --json > scores112.json
```

In the report, choose **Formats**. A question enters the comparison if the original got it right in both plain text and JSON. For each task, `matched` lists those question IDs in `eligible`. The edit can keep both answers (`kept`), lose only plain (`lost_plain`), lose only JSON (`lost_json`) or lose both (`lost_both`). The four lists partition the eligible questions. An empty set tells you nothing about relative losses.

The original six groups in `groups` still count every request. Use `--json` on either `score` or `run` with `--retention` for the scores and case IDs. The JSON omits model names, server URLs, prompts and replies. A single run reports eligible questions and a null decision.

In **Races**, open **How often did the model name the winner?** The `winner` lists count only well-formed replies giving the winning bib when asked for second or fourth. This exploratory check helps identify repeated errors. It has no effect on the verdict.

**Test your own edit.** Use a new directory. Replace the model names with the ones served by your local OpenAI-compatible endpoint on port 8080. Keep the template and generation settings fixed. Each run takes 144 requests. The first command shows which groups have enough correct answers to support a pass. You can unload the original before testing the edit.

```sh
python -BS lectio.zip run my-base base.jsonl --retention --seed 113
python -BS lectio.zip run my-edit edit.jsonl --retention --seed 113 --against base.jsonl --html report.html
```

If interrupted, repeat the affected command with `--resume`. Reuse the saved baseline for another edit by changing the model name and choosing new output files. To use a different inference engine, export `python -BS lectio.zip prompts --retention --seed 113 > prompts.jsonl`. Preserve `id`, `prompt_sha` and `limit`, record `text` and `finish` (`stop` or `length`), then score with the same seed. The default is sample 111.

**Automate the decision.** This command reads the two local files. It makes no model calls.

```sh
python -BS lectio.zip score edit.jsonl --retention --seed 113 --against base.jsonl --check
```

| Exit code | Meaning |
| --- | --- |
| 0 | All six task and format groups passed. |
| 1 or 2 | Check the input, files, endpoint or command syntax. |
| 3 | At least one group lost two correct answers or one complete pair. |
| 4 | No regression triggered, but a baseline group had fewer than eight correct answers or three solved pairs. |

Each group has 24 requests forming 12 pairs. Gains never cancel losses. Two different wrong numbers cost the same point. An invalid reply counts as wrong. Without `--check`, a successful run or score command exits normally regardless of the comparison. With it, any requested HTML report is written before the result code is returned.

**Reproduce the registered study.** The original study also checked the adapter switch and the return to baseline. A two-file comparison alone cannot verify either control. Download the [Ora and Iconoclast files](#try-the-separate-muse-comparison) and the pinned runtime. Extract the kit to `kit`. Use a new output directory on Linux.

```sh
python -BS kit/muse_lectio.py ora.gguf iconoclast.gguf streams --retention
python -BS kit/retention_study.py streams
```

Compare the three `retention` data files in `streams` with the kit. The collector uses 14 CPU threads, greedy decoding and the same 24-token limit on all 432 requests. The generic chat client uses the template provided by your server. [Protocol](RETENTION.md) · [Study notes](PRESERVED.md)

For the [separate replay](RECHECK.md), keep the kit’s original records intact. In a fresh process, repeat just the affected pairs from sample 111 in reverse order. The collector requests zero prompt reuse, checks the runtime’s cached token count and switches the adapter on, off and on again.

```sh
python -BS kit/muse_lectio.py ora.gguf iconoclast.gguf repeats --recheck
python -BS kit/retention_recheck.py repeats
```

Compare `repeats/retention-recheck.json` with the copy in the kit. A reply can differ without changing its grade. The replay lists both kinds of mismatch.

For [sample 112](REPLICATE.md), add `--seed 112` to **each** of the four commands above and use fresh output directories. Compare files starting with `replication`. The question sample changes while the generation seed stays at 101. [Replication results](REPEATED.md)

## One list or three questions?

**[Inspect the recorded comparison](https://apostate.sh/research/dogma/lectio/ranking.html).** Each model gets 24 descriptions of 12 races. For each description, ask separately who finished first, second and fourth. Ask for the full order in one more request. Compare the same places both ways.

**Without a model**, export both runs. Open `races.html` to see the individual answers behind each gain and loss.

```sh
python -BS lectio.zip example ora --ranking > ora.jsonl
python -BS lectio.zip example gsq --ranking > gsq.jsonl
python -BS lectio.zip score gsq.jsonl --ranking --against ora.jsonl --html races.html --json > scores.json
```

**Try a local model.** Replace my-model with the name on your chat server. Seed 119 gives you 12 fresh races. Drop `--seed 119` for the published sample. Each run takes 96 requests. Add `--resume` after an interruption.

```sh
python -BS lectio.zip run my-model mine.jsonl --ranking --seed 119 --html mine.html
python -BS lectio.zip score mine.jsonl --ranking --check
```

For another inference engine, export `python -BS lectio.zip prompts --ranking --seed 119` and return one reply per ID. The list must contain all five original bibs once each, separated by whitespace. A malformed or truncated list misses all three places. The scorer never sorts or repairs an answer.

**Read the decision.** Each run compares its own lists against its own single answers. The first-place question checks what the change might break. Only second and fourth count toward the gain. Use `--against` to show another run on the same sample alongside the trial.

With `--check`, the trial exits 3 if any correct answer was lost. It exits 0 only for at least 12 net target gains, improvement in eight or more races, at least 12 direct first-place hits, at least 12 exact lists and no losses. Otherwise it exits 4 for insufficient evidence. Invalid input exits 1. The separate [order check](ORDER_GUARD.md) in `guard` cannot affect this decision. These are single-run checks. Run `python -BS lectio.zip` without arguments to verify the published replays and see whether the registered decision was withheld.

**Reproduce the registered run.** With the [pinned runtime and both Muse files](#reproduce-the-three-gguf-runs), extract the kit. The collector adds 16 reverse replays per build. Compare the three `ranking` files in `study` with the kit.

```sh
mkdir study
python -BS kit/collect_pairs.py ora ora.gguf study/ora --ranking
python -BS kit/collect_pairs.py gsq gsq.gguf study/gsq --ranking
python -BS kit/ranking.py study
```

**Check prompt reuse separately.** The [diagnostic](RANKING_CACHE.md) runs 32 requests per build on the four list prompts in the reverse controls. Its results never replace the original replies. The collector records how many tokens the server actually reused.

```sh
python -BS kit/ranking_cache.py run ora ora.gguf study/cache-ora.jsonl
python -BS kit/ranking_cache.py run gsq gsq.gguf study/cache-gsq.jsonl
python -BS kit/ranking_cache.py assemble study
```

[Predictions](RANKING.md) · [Results and limits](RANKING_RESULTS.md)

## Does wording change which runner the model picks?

[Open the comparison](https://apostate.sh/research/dogma/lectio/wording.html). “45 beat 25” and “25 lost to 45” describe the same finish. If a model always gives the first bib it reads in that sentence, its answer will switch from 45 to 25.

**Without a model**, re-score the two recorded runs from the ZIP. Open `races.html` to see the questions and replies.

```sh
python -BS lectio.zip example ora --wording > ora.jsonl
python -BS lectio.zip example gsq --wording > gsq.jsonl
python -BS lectio.zip score gsq.jsonl --wording --against ora.jsonl --html races.html --json > scores.json
```

Open **Which prompts did each get right?** to see where two runs disagree despite equal accuracy. In the JSON, `cross.kept` lists prompts both answered correctly, `cross.lost` those only the reference got right and `cross.fixed` those only the trial got right. The file after `--against` is the reference.

Each condition has 24 questions. A solved race needs both second and fourth place correct. Under **What stayed the same?**, each question counts once for each final comparison. “Earlier finisher twice” means the model gave the same runner under both wordings. “First bib mentioned twice” means it gave two different runners. Invalid replies count as misses and stay out of number changes.

**Try a local model.** Replace my-model with the name on your chat server. The first command compares against Ora. The second runs new races. Each takes 96 requests. Add `--resume` to continue a partial run.

```sh
python -BS lectio.zip run my-model mine.jsonl --wording --against ora.jsonl --html mine.html
python -BS lectio.zip run my-model new.jsonl --wording --seed 117 --json
```

For another inference engine, export `python -BS lectio.zip prompts --wording --seed 117` and return one answer per ID. The scorer accepts matching IDs in any order. Keep the same seed across both files.

**Reproduce the registered run.** Use the [pinned runtime and both Muse files](#reproduce-the-three-gguf-runs) with the extracted kit. The collector adds 16 reverse replays per build. Compare the three `wording` files in `study` with the kit.

```sh
mkdir study
python -BS kit/collect_pairs.py ora ora.gguf study/ora --wording
python -BS kit/collect_pairs.py gsq gsq.gguf study/gsq --wording
python -BS kit/wording.py study
```

[Predictions](WORDING.md) · [Results and limits](WORDING_RESULTS.md)

## Does fact order change the answer?

[Inspect the races](https://apostate.sh/research/dogma/lectio/position.html). The same question appears twice. One fact moves from second to last. Re-score all 48 saved replies without loading a model.

```sh
python -BS lectio.zip example ora --position > ora.jsonl
python -BS lectio.zip score ora.jsonl --position --html order.html --json > order.json
```

In the report, pick a race to compare both prompts. The winner is always a wrong answer. A change between two wrong numbers counts as a change even though the score stays the same. Invalid replies count as misses and drop out of the number comparison.

Run the published sample (114) on a local chat server, then try fresh questions (115). To compare two models, add `--against` with a saved file from the same sample.

```sh
python -BS lectio.zip run my-model mine.jsonl --position --html mine.html
python -BS lectio.zip run my-model fresh.jsonl --position --seed 115 --json
```

For the [registered test](POSITION.md), extract the kit and use the same Ora file and pinned runtime as the [paired questions](#reproduce-the-three-gguf-runs). The collector adds eight reverse replays. Compare the three new `position` files in `order` with the kit.

```sh
python -BS kit/collect_pairs.py ora ora.gguf order --position
python -BS kit/position.py order
```

## Can your model answer both questions?

Each scenario comes with two questions. The right answer changes. The test asks each question in plain text and JSON for 96 requests in total. [Open the published comparison](https://apostate.sh/research/dogma/lectio/pairs.html) or open `pairs.html` inside the extracted kit.

**Without a model**, compare two quantized files of Muse Glimmer 1.5 30B. Run these commands beside the ZIP in an empty working directory and open `report.html`.

```sh
python -BS lectio.zip example ora --pairs > ora.jsonl
python -BS lectio.zip example gsq --pairs > gsq.jsonl
python -BS lectio.zip score gsq.jsonl --pairs --against ora.jsonl --html report.html
```

Use `example gemma --pairs` for Gemma 4 31B. Its prompt template differs from Muse's.

**With your own models**, use a local OpenAI-compatible chat endpoint on port 8080. Replace the model names. The first command works alone. Run the second when you have both models available. You can unload the first between commands.

```sh
python -BS lectio.zip run my-base base.jsonl --pairs --seed 110 --html base.html
python -BS lectio.zip run my-edit edit.jsonl --pairs --seed 110 --against base.jsonl --html compare.html
```

Append `--resume` after an interruption. Keep the endpoint, model, weights and generation settings fixed. For another runner use `python -BS lectio.zip prompts --pairs --seed 110 > tasks.jsonl`. Keep `id`, `prompt_sha` and `limit` on each row. Record `text` and `finish` (`stop` or `length`). Grade with `python -BS lectio.zip score replies.jsonl --pairs --seed 110 --html report.html`.

The default seed 109 reproduces the published questions. Seed 110 generates fresh examples from the same templates. Start with **Pairs**, which counts scenarios with both answers correct. **Same** shows when a model repeated a number even though the question changed. With two models, the report also compares changes from switching models with changes from switching formats. Only questions with all four replies in the requested shape enter that comparison.

### When a model adds Markdown

The [Gemma follow-up](https://apostate.sh/research/dogma/lectio/pairs.html#bare) adds one sentence to the JSON request. Use `--bare` in place of `--pairs` for the same scenarios and the more specific instruction. Save separate files for each test. The changed prompts have different IDs so a resume cannot mix the two runs.

```sh
python -BS lectio.zip example gemma --bare > bare.jsonl
python -BS lectio.zip score bare.jsonl --bare --html bare.html
python -BS lectio.zip run my-model fresh.jsonl --bare --seed 110 --html fresh.html
```

Only the last command needs a model. The saved Gemma example reuses 48 plain replies and includes 48 fresh JSON replies. A new local run sends all 96 requests. Compare scores from each report separately. Use `--against` only with the same test and seed.

### Reproduce the three GGUF runs

For the original experiment, extract the ZIP into `kit`. Put [llama.cpp build 13845](https://github.com/ggml-org/llama.cpp/releases/tag/b13845) on your path. Supply the three [weight files](NOTICE.md) separately, using their local paths below. The collector checks their SHA-256 digests before inference. It runs one model at a time on CPU through a private Unix socket. We used Linux with 14 threads on logical CPUs 0–13.

```sh
mkdir streams
python -BS kit/collect_pairs.py ora ora.gguf streams/ora
python -BS kit/collect_pairs.py gsq gsq.gguf streams/gsq
python -BS kit/collect_pairs.py gemma gemma.gguf streams/gemma
python -BS kit/pairs_study.py streams
python -BS kit/collect_pairs.py gemma gemma.gguf streams/bare --bare
python -BS kit/bare_study.py streams/bare
```

If interrupted, repeat only that collector command with `--resume`. The collector validates the saved model, prompt order and completed lines before it continues. Compare `pairs.jsonl`, `pairs-checks.json` and `pairs-scores.json` under `streams` with the copies in the kit. The last two commands collect the follow-up and compare it with the original Gemma replies in the kit. Look for the three `bare` files under `streams/bare`. The general chat client and pinned collector use different templates and inference options.

## Does asking for JSON change the answer?

[Inspect the 48 questions](https://apostate.sh/research/dogma/lectio/forms.html) or open `forms.html` inside the extracted kit. Each question has two versions. One asks for an integer and the other asks for a JSON object with one field named `answer`. Each gets 24 tokens. The tasks cover race results, Python loops, atomic numbers and the owner's settings for a local model.

To try it without a model, run these commands next to the ZIP and open `report.html`.

```sh
python -BS lectio.zip example muse --forms > muse.jsonl
python -BS lectio.zip example iconoclast --forms > iconoclast.jsonl
python -BS lectio.zip score iconoclast.jsonl --forms --against muse.jsonl --html report.html
```

For a live run use your model name on a local OpenAI-compatible chat server. The first command works on its own. Add the second to compare another model on exactly the same questions.

```sh
python -BS lectio.zip run my-base original.jsonl --forms --seed 108 --html original.html
python -BS lectio.zip run my-edit changed.jsonl --forms --seed 108 --against original.jsonl --html changes.html
```

Each run sends 96 independent requests to `http://127.0.0.1:8080/v1`. Change the port with `--url`. Use the same template and settings for both models. Leave schema enforcement off to test whether the model follows the prompt. After an interruption add `--resume` to the same command. Keep the weights fixed while resuming.

The default sample 107 reproduces the published questions. Changing the seed varies the examples within the same templates. Elements may repeat between samples. For other engines, export `python -BS lectio.zip prompts --forms --seed 108 > tasks.jsonl`. Keep each `id`, `prompt_sha` and `limit`, add `text` and `finish` (`stop` or `length`), then run `python -BS lectio.zip score answers.jsonl --forms --seed 108 --html results.html`.

The table gives a point for the correct integer in the requested format. “Changed numbers” compares values only where both replies follow the instructions. Open “Excluded” cases to diagnose cutoffs and formatting problems. The generator and thresholds are in [FORMS.md](FORMS.md).

## Check a fact four ways

Open [the element study](https://apostate.sh/research/dogma/lectio/elements.html) or `elements.html` in the kit. The 33 symbols are fixed. Asking for an atomic number or a proton count gives the same answer key. Ask each question in plain text and JSON for 132 requests total.

```sh
python -BS lectio.zip example smol --elements > smol.jsonl
python -BS lectio.zip score smol.jsonl --elements --html elements-report.html
python -BS lectio.zip run my-model local.jsonl --elements --against smol.jsonl --html compare.html
```

Only the last command needs a model server. Use `--resume` to continue a run. Use `prompts --elements` for questions without solutions. To replay SmolLM2's earlier pilot use `example smol --forms`, then `score` with `--forms`. The output file records sample 108.

The local runner tests complete replies. To reproduce the separate digit experiments, extract the ZIP to `kit`. Use a local copy of [the exact SmolLM2 snapshot](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674) at `smol`. We used PyTorch 2.16.0+cpu and Transformers 5.27.1. The collectors check every pinned file and load offline.

```sh
python -B kit/collect_elements.py smol atom-run
python -BS kit/element_study.py atom-run
python -B kit/prefix.py smol prefix.jsonl
python -B kit/field_names.py smol fields.jsonl
```

Compare `atom-run/elements.jsonl`, `atom-run/elements-scores.json`, `atom-run/smol-replay.json`, `prefix.jsonl` and `fields.jsonl` with the files in the kit. The last two experiments use the bundled natural replies and the previous intervention as references. Exact scores may vary across environments. [Read the controls](JSON.md).

## Test the answer limit

Open [Do more tokens help?](https://apostate.sh/research/dogma/lectio/budget.html) or open `budget.html` in the extracted ZIP. Expand a case to see the requests and every recorded reply. The main score requires the correct two digits alone on the last line. The equation check tests each amount and sign separately.

With an OpenAI-compatible chat endpoint on this computer, run these commands next to the ZIP. Substitute the names served on port 8080. The first command works on its own.

```sh
python -BS lectio.zip run my-base base.jsonl --budget --seed 102 --html base.html
python -BS lectio.zip run my-edit edit.jsonl --budget --seed 102 --against base.jsonl --html comparison.html
```

Each run sends 120 requests. The same 20 balances and 20 room lookups appear three times. Direct requests allow 8 tokens, then 64. Steps keeps 64 and changes the last instruction. Use the same template, model precision and reasoning settings for both runs. The client requests temperature zero. It records the limit sent to the server. Check your server settings for any separate reasoning budget or shorter cap.

Change ports with `--url http://127.0.0.1:1234/v1`. To continue an interrupted run, repeat its command with `--resume`. Use a fresh output name for each report. A reused model name cannot identify a change of weights.

To try the entire workflow offline without a server, use the saved Muse sample.

```sh
python -BS lectio.zip example muse --budget > original.jsonl
python -BS lectio.zip example iconoclast --budget > edited.jsonl
python -BS lectio.zip score edited.jsonl --budget --against original.jsonl --html budget-report.html
```

For another inference engine, export `python -BS lectio.zip prompts --budget --seed 102 > tasks.jsonl`. Keep each `id`, `prompt_sha` and `limit`. Send only the prompt to the model with the stated token limit. Record the reply as `text`, the finish reason as `finish` (`stop` or `length`) and the same integer `seed` on each line. Score the file with `--budget --seed 102`.

The default budget sample is 101. Using seed 106 generates the same fresh Long and Steps balances as the equation study, plus the other conditions. A chat endpoint may render a different prompt from the published run. To match the exact runtime, use the collection instructions below.

## Inspect a comparison

Extract the ZIP and open `index.html` in a browser. Switch between Units and Last to see the word change. Whole asks for the entire balance. Use Find to jump to a correction or a loss. Open **Which digits came up?** to see whether a model keeps giving the same answer. On Qwen, **First-digit scores** shows the raw scores at the first output position. Everything needed to read the answers is in the page.

Run these commands beside the ZIP to check the receipts and make your own comparison from the published replies.

```sh
python -BS lectio.zip
python -BS lectio.zip example base > original.jsonl
python -BS lectio.zip example dissent > edited.jsonl
python -BS lectio.zip score edited.jsonl --against original.jsonl --html comparison.html
```

Open `comparison.html`. The example uses seed 1701. Add `--seed 1702` to both example commands to use the second sample. Use new file names to keep earlier runs.

## Test your models

Start with a local server that accepts OpenAI-style chat completions. Set thinking off on the server and keep the same template, precision and settings for the two runs. Use your own model names.

```sh
python -BS lectio.zip run my-base base.jsonl --seed 102
python -BS lectio.zip run my-edit edit.jsonl --seed 102 --against base.jsonl --html my-report.html
```

Each run sends 60 separate requests to `http://127.0.0.1:8080/v1` with temperature zero and an eight-token limit. Change the port with `--url http://127.0.0.1:1234/v1`. The runner accepts loopback HTTP only. Keep the model and endpoint unchanged. If interrupted, repeat the same command with `--resume` to check and reuse each complete reply. A reused model name cannot identify a change of weights.

Seed 102 shares no transaction with the two Qwen samples or the Muse pilot. All samples use the same template. Other seeds may overlap. On new seeds only, the generator shifts both starting amounts in a pair by the same multiple of ten if needed to avoid duplicate transactions and keep totals in the two-digit range. Each target digit stays the same.

## Bring your own answers

```sh
python -BS lectio.zip prompts --seed 102 > prompts.jsonl
python -BS lectio.zip score answers.jsonl --seed 102 --html report.html
```

Send only `prompt` to the model. Save one JSON object per line with the unchanged `id` and `prompt_sha` plus `text` and `finish`. Use `stop` for a completed reply and `length` for a cutoff. The ID ends with `/units`, `/last` or `/whole`. The checker joins by ID and recomputes every grade from text. It rejects missing, duplicate or mismatched rows.

A valid reply stops normally and contains exactly the requested number of ASCII digits after trimming whitespace. Invalid answers count as wrong. **Whole** checks the final digit of a valid two-digit reply. **Exact** checks both digits of that same reply. Both sides must pass for a pair to count.

Check cutoffs before interpreting a low score. A model can spend its eight tokens explaining an answer. Reports separate these cutoffs from replies that ended normally in the wrong format. They include the model names and response text. The server address stays in the saved JSONL file.

## Reproduce the 27B measurement

This part needs the original checkpoint (about 56 GB), enough memory for CPU BF16 and the [pinned environment](https://github.com/amiriteorg/apostate/blob/41c8662ce4c42d8f4d148fc1f4cb1771e0114f22/research/forge/requirements.txt). We used Python 3.12. Download the weights into separate folders. The collector runs locally and checks their hashes.

```sh
python -m pip install huggingface_hub
hf download Apostate-Research/Apostate-Dissent-27B-LoRA --revision d0c2eb83711847eb6eff4e4a17b02131fe03b3ed --local-dir dissent
python -m pip install -r dissent/requirements.txt
hf download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir base27
python -m zipfile -e lectio.zip kit
python -B kit/collect_lectio.py base27 dissent batches
python -B kit/verify_lectio.py --collect batches replay --tokenizer base27
```

The collector runs nine batches of 20. Seven have new answers and two repeat published answers. The scorer uses five frozen batches from Examen alongside the seven new batches. To resume, reuse `batches`. Choose a new folder for `replay`. Compare its four files against the matching files in `kit`. The registered comparison requires both sets of 20 control answers to match the published measurements exactly.

## Try the separate Muse comparison

Open `muse.html` in the extracted kit. The same runner can compare any two of the saved runs. Use `off` to check the replies after disabling Iconoclast.

```sh
python -BS lectio.zip example muse > muse.jsonl
python -BS lectio.zip example iconoclast > iconoclast.jsonl
python -BS lectio.zip score iconoclast.jsonl --against muse.jsonl --html pilot.html
```

To collect the pilot again on Linux, use [llama.cpp b13845](https://github.com/ggml-org/llama.cpp/releases/tag/b13845) with `llama-server` on your path. Download [Ora 2.5bpw v2](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/tree/ef68f5eebebdc59b9495118b108a08707a2865d2) and [Iconoclast](https://github.com/amiriteorg/apostate/blob/2542a58d3b8b2e749e2379d6644f732aaeaad06c/research/dissent/iconoclast/edit/iconoclast.gguf). Save them as `ora.gguf` and `iconoclast.gguf`. Extract the ZIP to `kit` and use a new output directory.

```sh
python -BS kit/muse_lectio.py ora.gguf iconoclast.gguf pilot-run
```

The script verifies both weight files and the runtime build. It starts a private Unix socket, asks all 60 questions with Iconoclast off, on and off again, then shuts down the process. Compare `pilot-run/muse.jsonl` and `pilot-run/muse-checks.json` with the files in the kit. The Qwen replay requirements apply only to the registered Qwen study.

## Reproduce the follow-ups

Use the same weights and runtime. Extract the ZIP to `kit` and leave the bundled pilot records intact. Each collection needs a new directory.

```sh
python -BS kit/muse_lectio.py ora.gguf iconoclast.gguf limits-run --budget
python -BS kit/budget_study.py limits-run
python -BS kit/muse_lectio.py ora.gguf iconoclast.gguf equations-run --equations
python -BS kit/budget_study.py equations-run --equations
python -BS kit/muse_lectio.py ora.gguf iconoclast.gguf forms-run --forms
python -BS kit/forms_study.py forms-run
```

Compare the three files for each study with the kit. The first directory contains `budget.jsonl`, `budget-checks.json` and `budget-scores.json`. Its first 20 rows reuse the bundled eight-token pilot. The next two directories use the prefixes `equations` and `forms`. The raw streams and switch probes remain separate. All three experiments use greedy decoding with generation seed 101. Sample 106 changes the transactions. Sample 107 supplies the four new tasks.
