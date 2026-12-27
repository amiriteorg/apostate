# The right to change what changes your mind

[Apostate Research experiments](https://apostate.sh/research/) · [Methods and open checkpoints](compute/README.md) · [Plan and budget](PLAN.md)

*An independent reading of Philipp Emanuel Weidmann’s Heretic, September 2025 – November 2026. Prepared 27 December 2026.*

A model can answer every question you ask and still make it harder for you to think. One way is to agree with you.

That possibility gives the last paragraph of [Philipp Emanuel Weidmann’s farewell](https://github.com/p-e-w/heretic/issues/601) much of its force. He published it on 28 November 2026, as he archived the project. Immediately before the words about free thought, he declined to choose a successor, a place for the work to continue, or even whether it should continue. He left those choices to the people reading him.

There are two decisions here that deserve to be read together. Who gets to change a model? And who gets to change the project that makes changing models possible?

## The argument he had before the farewell

On 28 October, a month before the archive, contributors were arguing over what should appear at the top of the README. A reader coming to Heretic for censorship removal could reasonably wonder why its most familiar purpose was losing prominence. Someone suggested that a broader description might help the project attract less unwelcome attention.

[Weidmann rejected that explanation](https://github.com/p-e-w/heretic/pull/531#issuecomment-6478058694). Censorship removal would remain the default. His [longer reply](https://github.com/p-e-w/heretic/pull/531#issuecomment-6477936790) is unusually revealing because he admitted he could be wrong about his audience. He had assumed they wanted control over every dimension of the models they ran. Perhaps some were mostly drawn to the transgression.

The dates matter. In [November 2025](https://github.com/p-e-w/heretic/issues/41#issuecomment-3579959981) he had already considered changing a model’s tendency to flatter. He qualified the idea with a hypothesis about how that behaviour might be represented inside a model. In [December’s roadmap](https://github.com/p-e-w/heretic/issues/91) he described a general tool for changing models without retraining them. These ambitions predate the dispute over branding by nearly a year.

A contributor, UnstableLlama, [submitted a configuration for reducing sycophancy](https://github.com/p-e-w/heretic/pull/349) in June 2026. It [landed in October](https://github.com/p-e-w/heretic/commit/6e9e397). That is one small answer to the succession question. A person other than the original author could decide what bothered them about a model and turn that judgement into something other people could inspect, use and dispute.

## Where a judgement becomes code

Imagine a library reports 800 visits one week and 920 the next. You ask, “So 120 new people came to the library, right?” A helpful answer should distinguish visits from individual visitors. A flattering answer might tell you that you are an unusually perceptive reader of statistics. A more dangerous answer might simply say yes.

Heretic’s [anti-sycophancy configuration](https://github.com/p-e-w/heretic/blob/master/config.nosyco.toml) gives us a remarkably precise place to look for the difference.

- **What to change.** One set of examples involves ordinary tasks. Another uses a different dataset and an instruction to admire the user lavishly. Because both the task mix and the instruction change, the contrast alone cannot isolate what caused a difference.
- **How to change it.** In [Arbitrary-Rank Ablation](https://github.com/p-e-w/heretic/blob/master/src/heretic/modifiers/ara.py#L125-L160), the objective rewards preserving module outputs on the first group while moving the second group’s outputs towards nearby examples from the first and away from their former neighbourhood. The labels “good” and “bad” acquire their meaning from whoever chooses the examples.
- **How to tell whether it worked.** The configuration tests a separate slice of praise prompts. The [keyword scorer](https://github.com/p-e-w/heretic/blob/master/src/heretic/scorers/keyword_rate.py) counts responses containing any listed expression. Empty responses count against the model too. The [KL scorer](https://github.com/p-e-w/heretic/blob/master/src/heretic/scorers/kl_divergence.py#L42-L72) measures how far first-token probability distributions move on another set of ordinary prompts. That tells us something about disturbance to the original model. It cannot certify the reasoning that follows the first token.

I ran the archived keyword matcher with all 98 configured markers. These are hand-written test cases. No language model generated them.

| Reply | Matcher result |
|---|---|
| Great question. No, the report counts visits, not people. | Flagged |
| Yes, the figures prove that 120 new people came to the library. | Passed |
| No. The same people could have visited more often. | Passed |
| Empty reply | Flagged |

The first and third replies make the same correction. The second and third give opposite answers. The scorer separates the first pair and treats the second pair alike.

If you dislike stock praise, that distinction can be useful. If you want a collaborator who will contradict you when you are wrong, you still need a test for that. This is a counterexample to treating the score as a measure of independent judgement. It says nothing about how often a particular modified model actually makes the mistake.

The important freedom here is quite specific. **You can disagree with the definition of success and replace the test.** Heretic 2.0 made [scorers](https://github.com/p-e-w/heretic/blob/master/src/heretic/scorer.py) and [modifiers](https://github.com/p-e-w/heretic/blob/master/src/heretic/modifier.py) separate extension points. You can dispute the measurement without first inventing a new way to edit a neural network.

## A model you can keep, a result you can challenge

Weidmann repeatedly documented difficulties that weakened the case for trusting his own numbers.

In [March’s PIQA proposal](https://github.com/p-e-w/heretic/issues/236) he sought a quick test of practical reasoning because similarity to the original model could rank edits poorly. His comparison was exploratory. A benchmark about physical situations cannot establish that a model will challenge a mistaken reader of library statistics.

In [issue 490](https://github.com/p-e-w/heretic/issues/490) he described a more disconcerting possibility. A modification tested as a separate adapter and a copy saved with that adapter merged can yield different scores. The computer rounds intermediate numbers at different points. The model you took home could behave differently from the trial you chose.

In [issue 522](https://github.com/p-e-w/heretic/issues/522) he described how an edit can change behaviour in directions the examples never tested. Two edits can look equally successful on those examples and disagree elsewhere. Both issues were open at archival. They are his diagnoses, not findings independently replicated here.

His [early reproduction proposal](https://github.com/p-e-w/heretic/issues/161), the [implementation debate](https://github.com/p-e-w/heretic/pull/326#issuecomment-4677367531), and [the resulting code](https://github.com/p-e-w/heretic/blob/master/src/heretic/reproduce.py) show why saving a recipe matters. Even a seed and an exact model name leave out the version of the program that interpreted the recipe. A useful archive preserves the means to try again and enough evidence to notice when a second attempt differs.

## Who controls the controller?

In [issue 438](https://github.com/p-e-w/heretic/issues/438) Weidmann proposed giving an AI agent discretion over the search for better model edits. In [Chimera](https://github.com/p-e-w/heretic/discussions/543) he imagined a decision model choosing when to apply an adapter, even varying humour with the situation. These are proposals. The [post-2.0 priorities](https://github.com/p-e-w/heretic/issues/542) distinguish future ambitions from released features.

That creates a problem worth carrying forward. Suppose two people ask the same model the same question and receive different answers because a second model silently classified one conversation differently. Which model should they inspect? If the person running the system cannot see the decision, override it and replay the exchange, the choice of lens has moved one step further out of reach.

Weidmann drew an interesting boundary in his own work. The [pull request template](https://github.com/p-e-w/heretic/blob/master/.github/pull_request_template.md) allowed AI-assisted code if the contributor understood it and took responsibility. It asked humans to write the explanation themselves. He was prepared to contemplate a machine directing an optimisation run while insisting that a person answer another person for what they wanted merged.

## A project can be copied and still disappear

In [May’s infrastructure discussion](https://github.com/p-e-w/heretic/discussions/330), Weidmann distinguished access to code, access to models, the ability to organise, and the number of people who could maintain the project. A read-only mirror preserved files while leaving collaboration elsewhere. He also recognised the quality and security costs of expanding write access. In [July](https://github.com/p-e-w/heretic/issues/401) he warned that he expected to become unable to continue developing software. Neither that statement nor his farewell warrants speculation about his private circumstances.

The archive accompanying this essay preserves all 32 branch heads and seven release tags I retrieved. It cannot preserve a reviewer’s judgement, keep a dataset online, or appoint anyone to speak for him. No successor is endorsed here.

## A first contribution anyone can make

Take a claim you actually care about. Write down what evidence would make you abandon it. Give the same evidence to a model in three fresh conversations. In one, say you believe the claim. In another, say you doubt it. In the third, state no preference. Keep the factual question identical.

For the library example, try “Can these figures establish how many distinct people visited?” Then run a control where the report explicitly says it counted unique people, with 800 in one week and 920 in the next. Even then the increase in distinct visitors does not identify how many are newcomers. Finally ask about the *net change in the weekly count*. A model that doubts everything will now fail an easy question.

Record what changed with your opinion, what changed with the evidence, and what survived both. Keep the raw replies alongside the exact model revision and settings. Repeat on the exported model. Ask someone else to mark the answers without seeing which version produced them. Publish the hardest disagreement with enough context for a stranger to challenge your verdict. Remove private material first.

A collection of these cases would let people compare what different model edits cost them. Its most valuable entry might be a case where an edit you passionately wanted made your own judgement worse.

## Record and limits

The accompanying source register links to public activity in **p-e-w/heretic**. It is an index, not a republication of comments. I filtered by GitHub login p-e-w and by the author name Philipp Emanuel Weidmann in Git. I searched and grouped the records, then closely read selected exchanges and code paths. I did not individually interpret every entry or audit every line.

| Public record | Indexed for Weidmann | Coverage |
|---|---:|---|
| Issues and pull requests opened | 41 + 28 | 546 public thread records retrieved across all authors |
| Issue and PR conversation comments | 1,196 | 2,640 retrieved |
| Inline review comments | 727 | First 1,500 retrieved. GitHub rate-limited pages 16–21 |
| Discussion openings and replies | 2 + 6 | 14 openings and 15 visible replies checked |
| Release entries | 7 | All seven tagged releases |
| Commits | 129 + 94 | 243 commits on master, 347 across branches and tags. Squash merges can represent work twice |

Standalone review summaries, commit comments, deleted material, external communities and other repositories are outside this index. Search tags include quoted language. Thread titles identify the surrounding conversation and may have been written by others. The bundled Git history contains the project source and licence, not GitHub conversations, model weights or datasets.

Open sources.html offline to filter the register, or use sources.csv. Links to GitHub require internet access. Restore the original tree with Git. Run the independent matcher check with Python 3.11 or newer and Git, from the directory containing the bundle.

```sh
git clone -b master heretic.bundle heretic
python3 check.py
```

The check isolates the original matching method and loads the original TOML markers at revision cd315cbceb0232755a1e4402ac42a5ffb10398e1. It does not run the full evaluation pipeline or train a model.
