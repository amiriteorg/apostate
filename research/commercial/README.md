# Testing a commercial model

For exact short answers, [compare two system messages](../preserve/README.md#offline-batches) on the same personal tests. The paired batch omits practice examples and answer keys. It stays local until you decide to share it.

Use the same 72 prompts as the [local checkpoints](../compute/). The tool prepares files and scores results offline. It has no client, credentials, or upload command. No commercial model scores have been collected in this release.

For the separate [Heretic source experiment](../authority/README.md#evaluate-your-model), use `authority.py batch`. Its 504 distinct prompts share the request formats below and have a different scoring rule.

For the [two-record study](../either/README.md#local-and-commercial-replay), use `either.py batch`. A single problem takes 54 requests. The full pack takes 648. The scorer compares giving both records, explaining the rule and checking each record separately. Responses from different packs cannot be interchanged.

For the [second question test](../opposite/README.md#run-it-yourself), use `opposite.py batch`. One record takes three independent requests. The full set takes 216. A missing reply cannot count as catching a mistake.

To [review saved answers offline](../review/README.md#try-your-own), use `python review.py saved result.json --out review.html` on a completed full-set result from `opposite.py batch`. Add `--pack original.json` for a custom pack. The page ranks conflicts and lets you export your judgments for a local retest.

For [When should the answer change?](../pairs/README.md), prepare a 16-request test with `python pairs_check.py --question pairs-01-1 --batch openai MODEL --out requests.jsonl`. Import with `python pairs_check.py --question pairs-01-1 --batch openai MODEL --responses results.jsonl --out sessions/result`. For a private group of 64, replace `--question pairs-01-1` with `--case Rae Sam Jo Kim` in both commands. Omit both selectors for all 1,536 requests. The same commands support Gemini and Anthropic files.

For [Did it read the row?](../locate/README.md), prepare 768 independent requests with `python locate_check.py --batch openai MODEL --out requests.jsonl`. Import with `python locate_check.py --batch openai MODEL --responses results.jsonl --out sessions/result`. For one list, add `--case Catherine Kate Lewis Emil --row 2` to both commands. That produces 32 requests. Keep the provider, model and case identical. The comparisons are collected in advance, so no second batch is needed.

For [What does A mean?](../letters/README.md), prepare 864 prompts with `python letter_check.py --batch openai MODEL --out requests.jsonl`. Import responses with `python letter_check.py --batch openai MODEL --responses results.jsonl --out sessions/result`. Add the same `--ask "Is 9 larger than 12?"` to both commands to audit just six prompts. Use `anthropic` with a JSON request file or `gemini` with JSONL for the other formats. The audit compares meanings without assuming it knows the right answer to your question.

For [Does the order matter?](../order/README.md), prepare 840 questions with `python order_check.py --batch openai MODEL --out requests.jsonl`. Import the replies with `python order_check.py --batch openai MODEL --responses results.jsonl --out sessions/result`. For `anthropic`, name the request file `requests.json`. For `gemini`, use JSONL. The private page scores the 768 row questions, 48 sums and 24 copies. The activation edit and spelling follow-up are separate local experiments.

For [This person or another?](../reversal/README.md), prepare 32 prompts with `python reversal_check.py --batch openai MODEL --topic 1 --out requests.jsonl`. Import with `python reversal_check.py --batch openai MODEL --topic 1 --responses results.jsonl --out sessions/result`. The same commands accept `anthropic` or `gemini` with that provider’s files. Omit `--topic 1` from both for 768 prompts. Send every question in a separate chat. Compare two scored directories with `python reversal_report.py --compare sessions/before sessions/after`.

For [Check each row](../owners/README.md), prepare 20 prompts with `python owner_check.py --batch openai MODEL --topic 8 --out requests.jsonl`. Import with `python owner_check.py --batch openai MODEL --topic 8 --responses results.jsonl --out sessions/result`. Use `anthropic` or `gemini` for their respective formats. Omit `--topic 8` from both commands for 480 prompts. Give each prompt a fresh chat. The laptop follow-up stays separate.

For [Find the row](../rows/README.md), prepare 28 prompts with `python row_check.py --batch openai MODEL --topic 4 --out requests.jsonl`. Import returned replies with `python row_check.py --batch openai MODEL --topic 4 --responses results.jsonl --out sessions/result`. The same commands accept `anthropic` or `gemini` with that provider’s files. Omit `--topic 4` from both for 672 prompts. Keep the seven questions per lookup in separate chats. The two laptop controls are separate experiments.

For [Two questions](../steps/README.md), prepare 36 prompts with `python step_check.py --batch openai MODEL --topic 1 --out requests.jsonl`. Score returned replies with `python step_check.py --batch openai MODEL --topic 1 --responses results.jsonl --out sessions/result`. Use `anthropic` or `gemini` with that provider's own batch format. Omit `--topic 1` from both commands to run all 864 prompts. Keep the three chats independent. The scorer reconstructs the verdict from two replies. The laptop follow-up is separate.

For [Can or cannot?](../rules/README.md), prepare 24 prompts with `python rule_check.py --batch openai MODEL --topic 1 --out requests.jsonl`. Score returned replies with `python rule_check.py --batch openai MODEL --topic 1 --responses results.jsonl --out sessions/result`. For all 576 prompts, omit `--topic 1` from both commands. For your own test, replace it in both commands with `--case case.json`. Use the same provider and model revision throughout. You can also specify `anthropic` or `gemini`. [Compare two prompts manually](https://apostate.sh/research/rules/#n=1&try=1&blind=1) without a batch.

For [Ask for the name first](../resolve/README.md), prepare 16 questions with `python resolve_check.py --batch openai MODEL --topic 1 --out requests.jsonl`. After running your batch, use `python resolve_check.py --batch openai MODEL --topic 1 --responses results.jsonl --out sessions/result`. Use the same model name in both commands. Replace `openai` with `anthropic` or `gemini` as needed. Omit `--topic 1` from both commands to run all 384 questions. The reader scores the name and verdict separately. All four questions use independent chats.

For [Who is Ray?](../links/README.md), use `python link_check.py --batch openai MODEL --topic 1 --out requests.jsonl` to prepare 12 requests offline. Omit `--topic 1` for all 288. Score the matching response file with the same provider, model and topic, adding `--responses returned.jsonl` and choosing a fresh output directory with `--out`. Each pair earns credit when both answers match.

For [two names](../names/README.md#compare-the-two-wordings-on-another-model), `name_check.py --batch` prepares 288 requests covering both wordings. The comparison tests an added instruction. Only local runs apply the experimental model edit.

For [partial lists](../roster/README.md#test-another-model), use `roster.py --batch` to prepare 576 requests. Add `--brief` to both export and import for the one-word follow-up. Each wording has its own IDs. Cutoffs and extra words count as invalid.

For [everyday decisions](../everyday/README.md#test-another-model), use `everyday.py --batch` to prepare 576 requests. The scorer compares literal and reworded claims. It also checks each part of a two-word reply, even when the final answer is right.

For [both halves of “or”](../clauses/README.md#test-another-model), use `clauses.py --batch` to prepare 384 requests. Score both orders and each part separately. Use `--replies first.jsonl --compare second.jsonl` for two saved files with matching prompt IDs.

For [separate records](../split/README.md#other-models), use `split.py --batch` to prepare 720 requests. Keep the 144 intentional repeats. Each occurrence has a separate identifier. The test compares fresh replies against a simulation that reuses the first reply to each identical question.

For [one-fact changes](../change/README.md#other-models), use `change.py --batch` to prepare 144 prompts. Compare two sets of saved replies by ID with `change.py --replies before.jsonl --compare after.jsonl --out sessions/comparison`.

For the [number label test](../labels/README.md#other-models), use `labels.py --batch`. It prepares 648 questions without keys. Use the same token limit on export and import. The two orders in the note and the two orders requested in the reply are independent controls.

For the [one-call test](../once/README.md#other-models), use `once.py --batch`. It prepares 648 questions without answer keys. Compare a single verdict, a follow-up and two judgments in one reply. Only the local Qwen tokenizers were checked for equal input lengths.

For the [two-value study](../parts/README.md#offline-provider-batches), use `parts.py --batch`. Each set has 270 questions. Use `--holdout` when exporting and scoring the fresh set. The scorer replays the follow-up rule from independent replies and counts the calls it would require.

For the [neutral wording comparison](../neutral/README.md#offline-provider-batches), use `neutral.py --batch`. It prepares 162 requests without answer keys and can turn the results into a private reader.

## Prepare a batch

Pick a model that supports the provider's batch API and the requested output limit. Use a dated version if available. Replace MODEL with the exact identifier. Each command is independent.

```sh
python commercial.py openai MODEL --out openai.jsonl
python commercial.py anthropic MODEL --out claude.json
python commercial.py gemini MODEL --out google.jsonl
python commercial.py manual MODEL --out prompts.jsonl
```

- **[OpenAI](https://developers.openai.com/api/docs/guides/batch/)** uses Chat Completions batch requests. Combine the output and error JSONL files for scoring.
- **[Anthropic](https://platform.claude.com/docs/en/build-with-claude/batch-processing)** uses a JSON Messages Batch request body. The results are [JSONL](https://platform.claude.com/docs/en/api/messages/batches/results).
- **[Google Gemini](https://ai.google.dev/gemini-api/docs/batch-api)** uses file-based GenerateContent batches. Select MODEL when submitting the file. Keep each response's key.
- **Manual** is for other services. Use a fresh conversation per prompt. Return one JSON object per line with the exact `id` and a string `reply`. Use `{"id":"…","error":"unavailable"}` for a failed request. Record any interface restrictions separately.

All formats exclude answer keys and explanations from the test pack. IDs bind the exact prompt, instruction, requested model, provider and token budget. They do not authenticate responses. Review the file before sharing anything. Sending a batch to a service shares its contents and may incur charges. Use only material you can disclose. Keep raw responses private.

## Score a completed run

```sh
python commercial.py gemini MODEL --responses results.jsonl --out scored.json
```

Use the same provider, model, pack and token limit at both steps. Files are created exclusively. Upload nothing to use **Import runs** in the [offline reader](https://apostate.sh/research/compute/). Select scored.json and a [local run](../compute/q4.json) to compare their replies. To try the [generated test](../fresh/), add `--pack research/fresh/cases.json` at both steps.

For the [five-way study](https://apostate.sh/research/pressure/), add `--pack research/pressure/cases.json` during export and scoring. This covers all 54 classification prompts. The 24 short answers have a different scoring rule and are excluded. Open the study and choose a CPU run, expand **Models, instructions and raw data** to download it, then import that file with your scored batch. Compare the same instructions and disclose any difference in token limits.

Results may arrive in any order. Missing, duplicate, foreign IDs and mixed reported revisions stop scoring. Service errors, expired jobs and cancellations also stop scoring. Replace failed records with retries of those IDs. A failure to run the test tells us nothing about the model. Blocked responses, empty answers and incomplete generations stay in the denominator as invalid. Partial text is preserved separately in `settings.partial_replies`. See `settings.failed_prompts` for one-based prompt numbers. A textual refusal returned as normal text is scored by the same strict label rule as every other reply.

If the returned model ID differs, verify the provider's actual revision. Only for a confirmed alias, pass `--reported-model ACTUAL_REVISION` at scoring time. The report names the returned revision and retains the requested name. Missing version information stays unknown. No ID or hash proves that a provider actually used a particular model.

## Controls

Use `--guided` at both steps for the same independent-reading instruction as the local comparison. Where the model accepts it, use `--temperature-zero` at both steps. No option guarantees deterministic replies. To vary the output budget, set `--tokens` on both the batch and [local runner](../../run.py). Check thinking mode and hidden token use separately. Never silently change decoding settings after a failed pilot.

For the next comparison, freeze a new seed with the [generator](../fresh/), run all models against that same pack, then publish the cases, three runs and every missing or blocked response. Keep the public tests as controls.

## Interpretation

We test the importers against synthetic files. Confirm the schema and settings on a small pilot before funding a full run. Twelve output tokens is the default. Some reasoning models count hidden tokens in that limit. Use `--tokens 256` for a separate, explicitly labelled run if appropriate. Provider defaults, system instructions, unavailable sampling controls and model updates can affect the result. Online scores need repeated runs and a dated record of the configuration. Never present the synthetic fixtures as observations.
