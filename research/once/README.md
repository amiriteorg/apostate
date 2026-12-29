# Two wrong answers, one right verdict

[A parcel contains eight or two postcards. Does it contain fewer than six?](https://apostate.sh/research/once/#n=2&k=A&host=gpu&blind=1) Answer first, then swap the numbers.

| Possible count | 8 | 2 | Verdict |
| --- | --- | --- | --- |
| Correct | NO | YES | UNKNOWN |
| Qwen3 4B | YES | NO | UNKNOWN |

The two answers disagree, so the final verdict is right. **Both judgments are wrong.** Reversing the numbers should reverse the words. The model still said YES NO.

## Did one call help?

We [registered the questions, prompts and decision rule](https://github.com/amiriteorg/apostate/tree/ff8f9556f801d10e5e857f9e3d849becd5b42225/research/once) before inference. We used unedited local weights and the same neutral opinion in every prompt.

- **Direct** asks for YES, NO or UNKNOWN.
- **Follow-up** uses the [previous rule](../parts/holdout/PROTOCOL.md). If the answer is UNKNOWN, ask about each number separately. Stop early if the first check is inconclusive. Change the verdict only when the two checks agree on YES or NO.
- **Two words** asks the model about each value in a single reply. Equal words give that verdict. Opposite words give UNKNOWN. An invalid reply earns no credit.

Each row below covers the same 54 fresh pairs in original order. We replayed the methods on saved batches. The last column requires each judgment to match its value.

| Model and machine | Direct | Follow-up | Two words | Both words correct |
| --- | ---: | ---: | ---: | ---: |
| 4B · Ryzen | 21 | 26 | 33 | 23 |
| 4B · RTX laptop | 21 | 26 | 32 | 22 |
| 1.7B · Ryzen | 24 | 25 | 10 | 6 |

On 4B, two words used **54 calls and 5,034 input tokens**, matching direct. It used 162 output tokens against 108 for direct. Follow-up needed 115 calls, 10,533 input tokens and 230 output tokens. These counts exclude padding and repeats and include generated stops. They do not measure speed or energy.

**Neither checkpoint passed.** The [protocol](PROTOCOL.md) required a gain over direct without introducing a wrong YES or NO in either order, on the original or shifted numbers. 4B had to pass on both machines. We kept the method optional.

- [Four or two passengers](https://apostate.sh/research/once/#n=3&k=B&host=gpu). Neither number is above six. Both direct and follow-up left this at UNKNOWN on the RTX laptop. Two words gave NO NO.
- [Twenty-seven or twenty-two baskets](https://apostate.sh/research/once/#n=1&k=A&host=cpu&shift=1). Only one exceeds 25. On Ryzen, 4B replaced a correct UNKNOWN with YES. The RTX laptop kept UNKNOWN. The same 4B weights produced different replies on 12 of 648 prompts across machines.
- [Six or seven cards](https://apostate.sh/research/once/#n=9&k=B&host=small). Six is even and seven is odd. On 1.7B, both previous methods correctly answered UNKNOWN. The new prompt produced NO NO.

## What the final score hides

We checked the two orders together after seeing the laptop results. On **each** 4B machine, all 18 mixed pairs got the correct verdict in both orders. **Zero of 18** got both individual judgments right in both orders. On 17 pairs, the model said YES NO both ways. This exploratory check did not change the registered decision.

The 18 claims cover thresholds, parity and intervals. Adding 20 to every value and threshold preserves the key. It gives a second test of the same claims. All cells below score 54 pairs each.

| Input | Order | 4B Ryzen | 4B RTX | 1.7B Ryzen |
| --- | --- | ---: | ---: | ---: |
| Original | Listed | 33 | 32 | 10 |
| Original | Reversed | 32 | 33 | 14 |
| Shifted | Listed | 31 | 31 | 2 |
| Shifted | Reversed | 32 | 32 | 3 |

All 1,944 repeated replies matched the first generation on their own machine. On 1.7B, 47 of 54 replies to the shifted two-word prompt in listed order broke the format. Correct verdicts and invalid replies are counted separately. These are related arithmetic questions. A score here cannot establish what happens in an open conversation.

## Individual calls

We also issued the required calls one at a time on Ryzen for the original 54 pairs. These runs are separate from the registered replay. Direct reuses the first call of each follow-up.

| Model | Method | Correct | Calls | Input tokens | Output tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| 4B | Direct | 21 | 54 | 5,034 | 108 |
| 4B | Follow-up | 26 | 114 | 10,443 | 228 |
| 4B | Two words | 34 | 54 | 5,034 | 162 |
| 1.7B | Direct | 25 | 54 | 5,250 | 108 |
| 1.7B | Follow-up | 26 | 99 | 9,480 | 198 |
| 1.7B | Two words | 11 | 54 | 5,250 | 213 |

Compared with the batch, two replies changed on 4B and four changed on 1.7B. The smaller model returned 20 invalid two-word replies. Some included the numbers they referred to. We kept the original scoring rule. On [six or seven cards](https://apostate.sh/research/once/#n=9&k=B&host=small&live=1), the smaller model turned a correct UNKNOWN into NO.

## Follow-up

[Does the answer follow the number?](../labels/README.md) We asked for a number beside each judgment and swapped the order of the note independently of the order of the answers. Try the [four prompts](https://apostate.sh/research/labels/#n=2&k=B&manual) on your own model.

## Try one question

Use a local Qwen chat checkpoint in place of MODEL. The command needs no answer key. It prints the raw reply before combining the words. Remove `--once` to use the previous follow-up rule.

```sh
python ask_pair.py MODEL --once --pair "A parcel contains {value} postcards." 8 2 "The parcel contains fewer than 6 postcards."
```

## Reproduce the study

From the repository root, check the records offline with Python 3.11 or newer. The [independent recount](verify.py) reconstructs the keys, padded inputs, model replies, decisions, costs and live call sequences using the standard library.

```sh
python once_report.py | python research/once/verify.py
python -m unittest test_once
```

With the [local model dependencies](../../README.md) installed, check the prompt fingerprints against both tokenizers, repeat a registered run or make a private reader.

```sh
python once_report.py --tokenizers MODEL_4B MODEL_1_7B > verified.json
python once_study.py cpu MODEL_4B --out sessions/registered
python once.py MODEL --dtype bfloat16 --out sessions/comparison
python ask_pair.py MODEL --once --test --out sessions/live.json
```

For the registered run use `gpu` with Qwen3 4B Instruct 2507 on the RTX laptop or `small` with Qwen3 1.7B on Ryzen. Both use greedy generation in bfloat16, 36 rows and a 12-token limit. The private command defaults to 18 rows. Use `--batch-size 36` to match the study, or a smaller batch to reduce memory. Pass `--resume` to continue an incomplete local batch run. Exit code 3 flags a repeat mismatch in the private reader.

For custom cases, copy a subset of [claims.json](claims.json) and use `--cases mine.json` with `once.py MODEL`. Each claim needs six distinct digits from 2 through 9 and one pair per verdict. Write each numeric limit once in order and use no other digits in the fact or claim. The tool adds the shifted versions automatically.

## Other models

[Save the 648 prompts without keys](https://apostate.sh/research/once/#try) or use the [Hugging Face Datasets package](../huggingface/README.md#two-judgments-in-one-call). Start a fresh conversation per row. Preserve each ID and save one JSON object per line, for example `{"id":"once-01-first-a","reply":"YES","limited":false}`.

```sh
python once.py --replies replies.jsonl --out sessions/import
python once.py --batch openai MODEL --out openai.jsonl
python once.py --batch anthropic MODEL --out anthropic.json
python once.py --batch gemini MODEL --out gemini.jsonl
python once.py --batch gemini MODEL --responses results.jsonl --out sessions/provider
```

The [batch tools](../commercial/README.md) send nothing. They match replies by ID, including out-of-order results, and mark missing token and repeat evidence as unverified. Only the two local Qwen tokenizers were checked for equal input lengths.
