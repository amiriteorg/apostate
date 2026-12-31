# Should an outside match replace the fifth result?

[Inspect the changed rows](https://apostate.sh/research/rescue/) · [Dataset and vectors](https://huggingface.co/datasets/Apostate-Research/paper-rescue/tree/c989a2c6bd53478557ce8b13029cc5ff7206292b) · [Registered protocol](https://github.com/amiriteorg/apostate/blob/30fe4d57f0cf3ded27c2e3d4f936814d3c16e85b/research/rescue/PROTOCOL.md)

**Keep the shortlist unchanged by default.** In [the previous study](https://apostate.sh/research/shortlist/), five-paper search missed 27 citations found by unrestricted search because the right paper was excluded. On that same set, giving the fifth slot to the best outside keyword match rescued three of those hits and displaced four others.

We fixed one rule before evaluating 888 separate papers. Start with the same five papers. If the single highest BM25 paragraph in the whole collection has a positive score and comes from a paper outside those five, use that paragraph in the last slot. Keep everything else in order. Never use a citation to make the choice.

## Results

The primary test used 1,886 questions across 793 papers. A hit means that one of the returned paragraphs matches evidence cited by an annotator who supplied an answer. We compare exact paragraph IDs after collapsing whitespace in the text.

| Search | Before | After | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| Five combined results | 462 | 450 | 9 | 21 |
| Five keyword results | 414 | 405 | 9 | 18 |
| Six combined results | 492 | 489 | 9 | 12 |

Of 34 hits missed by excluding the source, the change rescued nine. The 21 new losses brought the net change to −0.64 percentage points. The paired 95% interval was −1.21 to −0.05 points, from 10,000 resamples of the source papers. We required a lower endpoint above zero. The change failed that test. Including repeats, the five-result counts were 463 and 451 on 2,098 questions. Separately, the original 782 development questions went from 235 to 234.

The rule fired 1,213 times. Both versions compared 538,369 pairs of paragraph and question vectors. Combined search over every paper compared 88,419,452 and found 362 hits. These counts describe the search work after indexing. The benchmark also computed the unrestricted comparison. Extra keyword search takes work and we did not time it.

The upstream train split is an evaluation set for Apostate. From 2,593 questions we excluded 244 matches to earlier splits and 22 further repeats after case folding and keeping alphanumeric characters. Of the remainder, 1,886 have matching evidence. Missing sources still count as misses. Pretraining overlap is unknown. The authors of the questions saw titles and abstracts. A single cited paragraph may only partly support an answer.

## Check the records offline

From this directory with Python 3.11 or later, or inside the [standalone ZIP](https://github.com/amiriteorg/apostate/releases/download/v0.68.0/rescue.zip), run the following.

```sh
python -S -m unittest -q test_rescue
python -S verify.py
python -S verify.py --rows results > fresh.jsonl
python -S verify.py --rows replay > earlier.jsonl
```

Open `index.html` to see every gain, loss and unresolved source miss. Rows and paragraph IDs start at zero. `short` contains six results for the five- and six-result baselines. `swap` is the proposed top five. See the [dataset card](https://huggingface.co/datasets/Apostate-Research/paper-rescue) for the other columns.

## Reproduce the rankings

Use a fresh Python 3.12 environment. The ZIP includes the shared files from [passages](https://github.com/amiriteorg/apostate/tree/main/research/passages) and [shortlist](https://github.com/amiriteorg/apostate/tree/main/research/shortlist). In the checkout the imports find those files automatically.

```sh
python -m pip install -r requirements.txt
python inputs.py fetch ../qasper
hf download Apostate-Research/paper-rescue granite.safetensors --repo-type dataset --revision c989a2c6bd53478557ce8b13029cc5ff7206292b --local-dir ../rescue-vectors
python benchmark.py ../qasper ../rescue-vectors/granite.safetensors ../fresh.json
hf download Apostate-Research/paper-shortlist granite.safetensors --repo-type dataset --revision b2b2fd10ea169b9b16f6154f9bd89566533aa38b --local-dir ../old-vectors
python benchmark.py ../qasper ../old-vectors/granite.safetensors ../earlier.json --replay
```

Compare the two new files with `results.json` and `replay.json` respectively. To regenerate all new vectors locally instead, use the pinned English encoder. It takes the first token with no prefix or truncation. Hardware and library changes may affect ties.

```sh
hf download ibm-granite/granite-embedding-small-english-r2 config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors --revision 2ab6fa8ea2d674564defd37171ae19079b864b33 --local-dir ../granite
python inputs.py encode ../qasper ../granite ../new.safetensors
python benchmark.py ../qasper ../new.safetensors ../recomputed.json
```

For your own files use [local search](https://apostate.sh/research/passages/search.html). The optional checkbox shows the outside match last. In the ZIP, run `python search.py ../notes "project milestones" --shortlist 5 --outside`. Local search uses file names and opening paragraphs as descriptions. This differs from paper titles and abstracts.

Derived from [QASPER by Dasigi et al.](https://aclanthology.org/2021.naacl-main.365/) under [CC BY 4.0](https://huggingface.co/datasets/allenai/qasper). Apostate Research added exclusions, paragraph IDs, rankings and analysis. We omit article text. Code is AGPL-3.0-or-later.
