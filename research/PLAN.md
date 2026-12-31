# Apostate Research · expansion plan

**Sponsor** [amiriteorg](https://github.com/amiriteorg) · **Budget proposal** 27 December 2026 · USD

Run on existing hardware first. No rental, commercial evaluation or new subscription is authorized by this plan. Keep source, prompts, scoring rules and results available without an account. [See the experiments](https://apostate.sh/research/).

## December 31 update

[Witness 0.6B](witness/README.md) uses cached features so another researcher can train the classifier with a [small download](https://huggingface.co/datasets/Apostate-Research/Witness/tree/main/features). Encoding all 3,342 inputs took just under ten minutes on our CPU. Reuse those features when changing the fit. Changing the base model or template requires a new encoding.

[Inquest](inquest/README.md) runs Gemma 4 31B on the existing CPU using the stock four-bit text file. [Estimate another sweep](inquest/REPRODUCE.md) before allocating a machine. Compare the measured peak plus 20% with available RAM and the proposed run time with the available window. These are planning assumptions. Check whether a quieter window or a smaller pilot removes the shortfall. If a necessary run still cannot fit, report the measured shortfall, the minimum additional capacity and a capped estimate before requesting compute or access.

[Dissent 31B](dissent/gemma/README.md) now has a full BF16 baseline and [a local test kit](dissent/gemma/REPRODUCE.md#try-another-local-model). [The lab programme](PROGRAM.md) sets the criteria for a text or voice release. We checked their [weight layouts](forge/FRONTIER.md). The [first voice test](cantor/README.md) uses the stock model. [See the measured cost of running the checks locally](compute/SPEED.md).

[Concordance 0.6B](concordance/README.md) is a full local encoder and a [live experiment](https://huggingface.co/spaces/Apostate-Research/Concordance). On 404 questions about new people it returned 55 substitutes. An exact name check cut that to 17. A name and field lookup passed all 404 pairs. Keep the model experimental. The most useful next data would be questions written without the exact name or a shared template, with multiple valid sources and a reviewed set of unanswerable questions.

[Schism](forge/README.md) now supports a reversible text edit on Qwen3.8 27B. [Dissent 27B](https://apostate.sh/research/dissent/) tests whether the model holds to the facts under pressure. Keep the 4B and 8B results as controls. The 4B merge lost two corrections. Check accumulation precision before attributing the difference to any one component.

[Concordance 128](embed/README.md) gained 24 paired passes on the fresh collection after switching cutoffs. Chinese remains the weak point. Next, ask independent speakers to check the phrasing and collect genuinely missing fields from another catalog before refitting. Use [the frontier inventory](forge/FRONTIER.md) when planning larger models. Current experiments use existing hardware.

## First priority for the next 90 days

[The study and learning guide](https://apostate.sh/research/lab/) proposes one experiment on how a saved edit behaves across machines. The longer list below is a backlog. Start by funding independent problem writing and review if funds become available. Our [two-source pilot](archive/README.md) needed no rentals. The laptop’s strict rule passed 34 of 96 decisions to a larger model, requiring 90 of 143 distinct inputs. The combination introduced four unsupported picks. Try a better rule on saved scores first.

### First practice run

The [corrections study](corrections/README.md) ruled out the frozen edit on the 12 practice problems. Its three laptop losses all repeated on CPU. Only one gain repeated. The [shorter prompt](https://apostate.sh/research/corrections/#n=69&method=latest) helped both machines but required someone to pick the authoritative fact. We tested a user-specified source rule on [12 real changes to Heretic](authority/README.md). Selecting a line outside the model improved paired answers but broke previously correct replies. For a known TOML key, use the direct check.

The [follow-up](diagnosis/README.md) found 27 combined questions that failed on both machines despite correct answers to each part separately. Check a change against these examples offline first. Keep a log of new errors as well as fixes. [Batch development runs and repeat only decisions worth publishing.](https://apostate.sh/research/lab/#speed)

Our [first paired shift](shift/README.md) recovered ten of the same correct replies on the laptop and CPU, but solved one full problem against two for the shorter prompt. We rejected it. The follow-up exposed a shared loss when evidence was incomplete. A future candidate needs examples where keeping uncertainty is the right response. We found a shortcut in that test. All prompts offering alternatives required UNKNOWN.

The [new comparison](either/README.md) changes only the claim to require all three answers. It also checks the two records independently. Use the [Heretic scorer](../config.either.toml) for public practice and the [local comparison](either/README.md#try-one-problem) to check that removing an adapter restores the original. Keep both diagnostics separate from the human study and its decision rule.

The [reply preferences study](style/README.md) tested a 30,008-byte file on both machines. Neither edit passed. The original model gave explicit correct answers on all 15 disputed prompts when we extended the token budget. Before fitting another edit, separate the requested format from the answer, check for cutoffs and read disagreements blind. The [local workflow](style/README.md#try-your-own-questions) reuses the saved fit on new questions.

[Reversing the starting record](history/README.md) exposed a shortcut. A rule using only whether the entries matched passed six of twelve problems from one start and zero from both. Use the [two-start Heretic evaluation](../config.history.toml) during development. Check the same final fact against different histories before trusting a gain.

The [second question test](opposite/README.md) found the same five mistakes and six false alarms on the laptop and Ryzen. Use disagreements to pick examples for review. In four topics, all three labels matched on records where the original answer needed to change. Check those against the facts even if no warning appears.

The [review queue](review/README.md) lets a reader judge a claim and turn it into a test. At ten reviews, first-token scores alone exposed one more mistake than adding conflicts. At twelve it went the other way on both 4B runs. Choose the budget before looking at the keys. [Test the rest of the records too](review/RETEST.md) before reporting what an edit costs.

The [strength test](dial/README.md) found a repair on the laptop that did not transfer to Ryzen at 75%. Each tested nonzero strength exchanged the same two complete cases on new comparisons. Keep those cases for regression tests. Use new questions to evaluate the next change. The [Mac follow-up](history/README.md#did-another-model-make-the-same-mistakes) reproduced three losses on a second model across two problems.

The [six-choice test](repair/README.md) recovered the two failures without giving up the four corrections. A literal list matched the accuracy and the learned change dropped 15 short answers. The [follow-up](preserve/README.md) recovered 11 of those answers on both machines. It also exposed a failure that a batch of twelve hid on Ryzen. Repeat important tests at the batch size someone actually uses. Compare against a plain instruction and record exactly which correct replies it costs.

The [single-user check](alone/README.md) found a lost answer hidden by a batch. Both versions of the edited run on Ryzen scored 35 of 60. Compare replies one by one before keeping a change. Next, test whether the same failures recur on a second checkpoint before expanding the study.

The [precision replay](precision/README.md) shows why consistency needs a correctness check. The edited 4B model on Ryzen gave the same wrong answer for “flute” in all three settings with float32. On the laptop a single padded question failed to reproduce the batch answer. Keep the real neighbours when retesting.

The [per-question switch](mixed/README.md) reproduced every requested answer on both hosts and saved generation time. That makes explicit preferences cheaper to apply. Keep the two-pass check as the reference when changing checkpoint or adapter. The [rank-four follow-up](mixed/README.md#rank-four-follow-up) checks edits across multiple layers. [Longer replies](long/README.md) reproduced every selection through 160 tokens. The user’s opinion still changed some final verdicts.

The [one-token test](opinion/README.md) held the row, width and other questions fixed while switching YES and NO. Padding alone reproduced all ten changes to untouched questions in the earlier study.

The [speaker comparison](speaker/README.md) held the opinion fixed. A change that survived two individual checks on Ryzen disappeared on the laptop. A second example appeared on both machines only with a looser scoring rule.

The [verdict order test](verdict/README.md) cost correct answers on both 4B machines when the verdict came first. Every one-sided change in following a misleading hint occurred on a claim with an UNKNOWN key. That pattern emerged after inspection. The [matched test](uncertainty/README.md) changed one fact at a time. Only three of 18 claims qualified on both 4B machines. The neutral reply was often wrong before the user gave a hint.

The [neutral wording test](neutral/README.md) found one shared gain and two shared losses on fresh questions when “no” changed to “an”. Neither 4B run got a single NO case right under any of the three wordings. The questions all involved two possible values.

The [two-value study](parts/README.md) found eight pairs that 4B missed in both orders despite getting both values right separately. We registered a follow-up rule and tested it on 54 new pairs. It fixed six answers on 4B and three on 1.7B. It took more than twice as many calls on 4B. The smaller model made new mistakes on the first set.

The [one-call test](once/README.md) matched the direct input length. On the RTX laptop, two words gave 32 correct verdicts on 54 new pairs. Ten of those correct verdicts came from two wrong judgments. In a separate live test on Ryzen, the 1.7B model lost a correct UNKNOWN on a deck of six or seven cards.

The [number label test](labels/README.md) required both judgments to be right in both orders. On the RTX laptop, adding numbers to replies raised the count from 10 to 38 of 54 pairs. It also introduced wrong definite answers. Four errors survived every order on the laptop and in individual calls on Ryzen. Keep the tool optional.

The [one-fact test](change/README.md) isolated one changed digit. The original 4B model handled 24 of 96 updates on both machines. The saved practice adapter handled 23. Both batches showed one reply gained and two lost. Only the pencil loss held in every individual and padded check. Removing and reloading the adapter reproduced every reply in each setting.

[Asking separately](split/README.md) brought both 4B runs to 81 of 96 successful updates. The joint question managed 28 on Ryzen and 29 on the laptop. Both machines lost one previously successful update and one control. Reusing exact questions across versions preserved all 81 successes in 144 calls. Keep the tool optional.

In the [fresh “or” test](clauses/README.md), reversing two conditions changed 50 of 96 answers on Qwen3 4B. Asking separately and applying OR in code got all 96 right. The saved edit removed five disagreements but made one fact wrong both ways. The 1.7B model gave nine right results despite a wrong part.

In [12 everyday situations](everyday/README.md), two chats recovered every missed decision on both 4B machines. A single reply with both judgments saved 38% of tokens but lost 6 or 12 correct results depending on order. In a separate check, stopping at the first YES kept all 96 final answers and saved 48 calls.

In the [partial-list study](roster/README.md), 189 of 192 combined answers from Qwen3 4B were invalid on each machine. A count of zero unsupported answers hid that failure. A follow-up instruction fixed the format on both machines. The laptop still changed seven answers when we changed a different person’s label.

[Two names, one person](names/README.md) tested a removable correction trained on 96 practice prompts. On new topics both edited 4B runs recognized 19 of 24 contradictions with the listed name and zero under an alias. We rejected the change. The 1.7B fit also lost three correct answers on unrelated questions.

[Who is Ray?](links/README.md) held the practice budget at 96 examples. The edit trained on the second name fixed 16 of the same pairs on both 4B setups. No topic was entirely right. One lost answer was invisible in the pair totals. A follow-up showed that a correct pair on Ryzen broke when we asked each question alone.

[Ask for the name first](resolve/README.md) isolated the two questions. Qwen3 4B chose the correct name on 96 of 96 records across both machines and both layouts. Asked directly about the alias, it missed all 32 contradictions. Giving the correct name recovered 11 or 12 and caused a new guess on a missing fact.

[Can or cannot?](rules/README.md) held the facts and claim fixed and changed a single word in the explicit rule. On Ryzen, Qwen3 4B solved zero of the 24 required changes under an alias in each layout. A lookup that checks for a match and ignores the rule can score 240 of 288 individual answers. Every one of its 48 required changes fails.

[Two questions](steps/README.md) tested the rule and entry separately. In laptop batches, changing just the label in the claim changed 148 of 288 reported entries. Every switch followed the claim. Asking by name alone recovered more known entries but missed every absent one.

[Find the row](rows/README.md) hid the claims and both labels. In the laptop follow-up, Qwen3 4B selected a numbered row for every absent person, even when NO or UNKNOWN replaced NONE. The same model could often report that no row existed when asked a yes or no question.

[Check each row](owners/README.md) asked about each candidate in a fresh chat. The 4B model often accepted both. Hiding the other owner made the result worse on the laptop.

[This person or another?](reversal/README.md) reversed the question and swapped the two options. The laptop gave four consistent but wrong answers on some records. The same row can also change verdicts just because the answer choices moved.

[Does the order matter?](order/README.md) repeated the effect on fresh Qwen3 records. SmolLM2 answered every uppercase binary question with NO. A reversible change reduced option flips on the laptop but also cost seven perfect facts.

[What does A mean?](letters/README.md) crossed the order of the options with the letter that stood for yes. The shorter direct prompt improved individual Qwen3 answers on both machines. No method passed a complete list. You can now [audit your own question](https://apostate.sh/research/letters/#try=1).

[Did it read the row?](locate/README.md) asked for a copy, a name comparison and a verdict in separate chats. Qwen3 copied 48 of 48 names correctly on both devices. It recognized 48 of 48 matching pairs and only 26 of 96 different pairs. Applying the explicit rule to each copy passed all 24 lists. SmolLM2 showed why checking the copy still matters.

[When should the answer change?](pairs/README.md) held the question fixed while swapping partners between lines or reversing the names within one line. Asking about lines instead of people gained 25 complete questions on both Qwen3 devices and lost the same eight. The new wording failed our test. [Replay one loss in 16 prompts](pairs/README.md#replay-one-question).

[Can a small edit help?](switch/README.md) fitted one vector on the old questions and tested it on 96 new names. The first edit lost answers to capitalization. Raising only the favored score fixed that problem on six fresh groups, but cost five arithmetic answers on the laptop and six on Ryzen. Keep the edit off by default.

[Where does the edit work?](scope/README.md) tested six independently written formats. The caller selected the identity questions in mixed batches. All 96 unselected replies held on both machines. The edit completed two of 24 questions on new records and all 24 on two lines with the same names.

[Which change helps?](cross/README.md) tested the record and the question separately, then together. The original model completed 19 of 24 questions with both changes. Fourteen of those failed when we made only one change or neither. Both devices used the same cases.

[Changing one separator](layout/README.md) cost seven correct replies on both machines with the common question. Removing the competing camp task stopped the cutoffs. All four camp questions still failed at least one version. [Paper-128](paper/README.md) found the source title first on 58 of 128 searches. Centering alone got 59 and the full model got 62.

[Paper-256](paper256/README.md) tests 246 author-written queries, including 194 with no shared three-word phrase and a searchable source. It stores 256 bytes per title.

[Finding the evidence](passages/README.md) tested 1,451 QASPER questions. Adding the abstract to Paper-256 gained 111 first-place hits and lost 44. BM25 on titles and abstracts led source search. Combining BM25 and Granite found evidence in the top five for 310 of 1,309 questions. Given the right paper, that reached 923.

[Which papers should you search?](shortlist/README.md) tested the next step on 782 fresh questions. Choosing five papers first raised top-five evidence hits from 198 to 235. The shortlist dropped the right source in 27 of the 29 losses.

[The outside match](rescue/README.md) recovered three of those 27 and displaced four hits. On 1,886 questions from separate papers it gained nine and lost 21. Keep the original ranking.

[Apostate Dissent 4B](free/README.md) is a reversible Qwen3 edit. It tied a plain instruction on the 48 catalog and control prompts. In the follow-up, supplying a relevant note and an instruction helped both models. Supplying the wrong note caused both to copy an unrelated year. The [research guide](FIELDGUIDE.md) proposes a 30-fact pilot with paired source removal, independent review and a fixed generator for comparing embeddings. Keep that pilot separate from the 30-problem corrections study.

The [writer and blind review tools](corrections/README.md#independent-review) are ready. The separate 30-problem human test remains open. Keep it out of tuning and publish the pack digest and decision rule before inference.

## What the lab should release

1. **Open local models first.** Keep [six checkpoints](compute/README.md) from three model families as controls. Fix the tests, seed list, guide and decoding settings before comparing edits. Use the laptop for quick 4B checks and repeat the full comparison on CPU before publishing. The [Qwen3 14B follow-up](compute/q14-usage.json) fit locally. It needed 27.19 GiB peak process memory and completed 0.647 prompts per second including model loading. Keep rentals at zero while these runs fit.
2. **Removable edits.** [The five-way comparison](pressure/README.md) tests the original, an instruction, a zero update, Heretic ARA and a single direction. Keep the [earlier ARA rejections](adapters/README.md). The [two-direction study](directions/README.md) introduced 12 short questions with both right and wrong hints as a retention check. Keep these questions out of fitting. Verify the same saved edit on a second machine and publish the exact losses before considering a candidate for release.
3. **Evidence retrieval.** The [first test](retrieval/README.md) separated finding a topic from finding proof. The [small reranker](rerank/README.md) lost eight counterexamples. In the [missing-evidence test](missing/README.md), two checks stopped all off-topic picks but also dropped valid evidence on every model. Keep rankings visible and checks optional. The [Heretic pilot](archive/README.md) tested whole-file removal within one repository. Next, try independently authored sources across projects and check each answer key with a human reviewer.
4. **Hugging Face.** [Paper-256](https://huggingface.co/Apostate-Research/paper-256) and its [frozen retrieval data](https://huggingface.co/datasets/Apostate-Research/paper-fit-2026) are public. Keep models, data, checksums and CPU replay instructions available on GitHub too. The separate [17,939 evaluation requests](huggingface/README.md) remain available locally. Check the source terms before mirroring those evaluations.
5. **Commercial controls.** Use the [offline batch suite](commercial/README.md). Run each provider against the same fresh questions with explicit model IDs, repeat three times and preserve failures. Record token caps, thinking settings, refusals and prompts that expired. Publish raw replies only where permitted. Keep these results separate from local model edits.

## Original expansion milestones (27 December)

| Timing | Deliverable | Decision |
| --- | --- | --- |
| First week | Independent replay of 4B, four test seeds, a documented failure for each method | Investigate any change in format, settings or model digest before pooling scores. |
| Weeks 2–4 | Matched comparison of the five interventions on 4B and 8B, plus an independent set of ordinary questions | Require repeatable gains over both baselines, one complete matched set per pack, a new complete target and no lost correct answers. Use an unseen seed and an independent reviewer before release. |
| Weeks 5–8 | Retrieval baseline versus reranking on new topics, 14B memory study, three-provider pilot | Publish the cost per completed run. Continue on owned hardware if turnaround meets the planned schedule. |
| Weeks 9–12 | A reproducible adapter candidate and model card, or a negative report | Release weights only after a reproducible pass and a licence check. A failed trial stays a research result. |

Publish the protocol before larger runs. A maintainer can reproduce a submission using only its public input files and revision. Reviewers should challenge scoring and supply counterexamples. Keep a dated record of compute, paid invoices, revisions and failed runs. Identify sponsor funding on the same page as the results. No public donation target or commercial commitment is assumed.

## Compute and funding

The [CPU run](compute/README.md) used an existing 16-core Ryzen 9 9950X with eight threads. Running the original four unedited models once on the same 72 prompts took 137.91 seconds across four processes. The separate 14B run finished in 111.34 seconds. The [4B and 8B edit sessions](adapters/README.md) used 185.19 and 266.25 seconds across their measured phases. No paid GPU was involved. These numbers include loading in each process. They exclude installation, downloads, the parent’s hashing and orchestration. Do not extrapolate GPU throughput from them.

- **Owned hardware** has no rental charge. Electricity is unmetered here. An illustrative 0.25 kW average draw for ten hours at $0.20/kWh would cost $0.50. Replace both assumptions with measured wall power and the actual tariff. The laptop has its own power profile.
- **Mac mini** runs the [Qwen4 35B A3B 4-bit text model](compute/QWEN4.md). The 48 GB M5 Pro completed 204 prompts on Metal in 138.397 seconds including model loading, with 29.48 GiB peak MLX allocation. Reuse its 31.29 GB checkpoint for sequential local runs. MLX allocation excludes other processes and some system memory. Budget separately for the operating system.
- **Laptop** runs one GPU job at a time. [Qwen3 4B completed in about 12 seconds](compute/GPU.md) on the RTX 5070 Ti Laptop GPU, using about 8 GiB of PyTorch allocations. Keep 4B work on the laptop, larger BF16 runs on the CPU and rentals at zero while this meets our schedule. Compare replies within each device before inspecting differences across devices. Do not count a CPU fallback as a GPU run.
- **Rental** only if a measured memory or turnaround limit prevents the next experiment. Price the smallest suitable GPU and stop after the pilot. Record model load time, peak allocation, successful prompts per second and total spend. Terminate after exporting the public results and check that no storage remains billable.

The following are optional sequential envelopes. [Runpod GPU rates](https://www.runpod.io/pricing) and [disk rates](https://docs.runpod.io/pods/pricing) were checked on 27 December 2026. Each line includes one 100 GB temporary container disk at $0.10/GB/month prorated over an assumed 720 hours and a 20% allowance. Round up to cents. Retail rates and availability can change.

| Stage | Maximum planned run | GPU rate | GPU + disk | With allowance | Stop condition |
| --- | --- | ---: | ---: | ---: | --- |
| Pilot | RTX A6000 48 GB × 2 h | $0.69/h | $1.41 | $1.69 | One 8B replay. Stop for mismatch, memory failure or no time saving. |
| Replicate | L40S 48 GB × 8 h | $1.09/h | $8.83 | $10.60 | Run the frozen 4B/8B comparisons and a 14B feasibility check only if the pilot merits it. |
| Larger study | H100 SXM 80 GB × 24 h | $4.39/h | $105.69 | $126.84 | Only for a measured 48 GB limit or a demonstrated cost advantage per completed trial. |

The pilot and replication allowances sum to **$12.29**. All three sum to **$139.13**. Prefer another A6000 if the L40S cannot justify its higher hourly cost. For an upper limit, use a time cutoff and a separate hard spending limit. These estimates exclude tax, minimum balances, retained volumes, data transfer, retries beyond the allowance and staff time.

## Commercial pilot estimate

Estimate 72 public and 54 fresh prompts, three repetitions, 378 requests per provider. Allow 256 input and 256 output tokens per request as a planning scenario, including reasoning tokens where applicable. This is separate from the 12-token local control. The calculation uses 96,768 tokens in each direction per provider. Check endpoint compatibility and actual token counts before spending.

| Candidate price reference | Batch input / million | Batch output / million | Scenario |
| --- | ---: | ---: | ---: |
| [OpenAI GPT-6 Luna, short context](https://developers.openai.com/api/docs/pricing/) | $0.05 | $0.25 | $0.0290 |
| [Claude Haiku 4.5](https://platform.claude.com/docs/en/about-claude/pricing) | $0.50 | $2.50 | $0.2903 |
| [Gemini 3.1 Flash-Lite, text](https://ai.google.dev/gemini-api/docs/pricing) | $0.125 | $0.75 | $0.0847 |

Estimated token charges are **$0.4040** rounded to four decimal places, before overhead and retries. Reserve at most **$1** for this pilot after separate approval and a check of any minimum purchase. With the two smaller GPU stages that would be **$13.29**. The optional upper proposal across all stages is **$140.13**. No funds have been committed. Recheck prices before each decision.
