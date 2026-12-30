# Which papers should you search?

[Inspect the results](https://apostate.sh/research/shortlist/) · [Search your notes offline](https://apostate.sh/research/passages/search.html) · [Download the tools](https://github.com/amiriteorg/apostate/releases/download/v0.67.0/shortlist.zip) · [Data and embeddings](https://huggingface.co/datasets/Apostate-Research/paper-shortlist)

**Pick five papers first when searching this collection.** We found a cited paragraph in the first five results for 235 of 782 questions (30.05%). Searching all 13,266 paragraphs directly found one for 198 (25.32%). Both searches combined word matches with the same frozen embedding model.

The shortlist gained 66 hits and lost 29. It dropped the source paper in 27 of the losses. For example, [question 37](https://apostate.sh/research/shortlist/#method=five&group=fresh&view=excluded&q=37) had a citation in first place with unrestricted search. The paper ranked 165th by title and abstract. Once excluded, none of its paragraphs could surface. In [question 633](https://apostate.sh/research/shortlist/#method=five&group=fresh&view=reranked&q=633), the source came first but the citation slipped from fifth to seventh.

## Try it locally

Unzip the [small download](https://github.com/amiriteorg/apostate/releases/download/v0.67.0/shortlist.zip). Open `search.html` to search by word, or `index.html` to read the results. Both work offline. For plain Python, start in the unzipped folder. In a repository checkout run these search commands from `research/passages`.

```sh
python -S search.py ../notes "how did we measure latency"
python -S search.py ../notes "how did we measure latency" --shortlist 5
```

A blank line separates paragraphs. Give each UTF-8 text or Markdown file a descriptive name and first paragraph. These stand in for the title and abstract. The search tool includes the opening in results. The study searched only the separate body paragraphs. The tool defaults to all files since we have not tested the effect on personal notes. If no filename or opening matches, it searches everything. For combined search, add `--granite ../granite` after installing the dependencies and downloading the encoder below. [More search options](https://github.com/amiriteorg/apostate/tree/v0.67.0/research/passages#search-on-your-machine).

## What we measured

The [previous test](https://apostate.sh/research/passages/) suggested trying two steps. First rank papers by matching words in titles and abstracts using BM25. Then combine BM25 and Granite cosine ranks within the selected paragraphs. We used corpus-wide word statistics throughout. Each hit requires a paragraph cited by an annotator who supplied an answer, matched exactly after collapsing whitespace. A single citation can be incomplete.

| Search | Source kept | First | Top 5 | Top 10 | Mean reciprocal rank |
|---|---:|---:|---:|---:|---:|
| Combined, all papers | 782 | 87 | 198 | 261 | 0.1808 |
| Combined, one paper | 327 | 91 | 214 | 270 | 0.1872 |
| Combined, five papers | 444 | 98 | 235 | 295 | 0.2054 |
| Combined, twenty papers | 554 | 93 | 230 | 298 | 0.2007 |
| Words, all papers | 782 | 65 | 172 | 217 | 0.1529 |
| Words, five papers | 444 | 84 | 223 | 280 | 0.1872 |

We [registered five papers before ranking](https://github.com/amiriteorg/apostate/blob/67b514f54043f7a253792b19aa8078257d737b0e/research/shortlist/PROTOCOL.md). The top-five gain was 4.73 percentage points. A paired bootstrap with 10,000 resamples of 269 source papers gave a 95% interval of +2.43 to +7.05 points. First-place hits also rose. The result met both criteria. One and twenty papers were diagnostic comparisons.

Five papers reduced paragraph vector comparisons from 10,374,012 to 169,018 (98.37% fewer). That excludes indexing, paper selection and query encoding. We still embedded all paragraphs. We did not measure wall time.

**Limits.** Of the 547 remaining misses, 338 lost their paper and 209 kept it. [QASPER](https://aclanthology.org/2021.naacl-main.365/) writers saw titles and abstracts, which may help paper selection. A question may fit several papers. We measured retrieval only. We did no fitting and cannot rule out pretraining overlap.

The 281 development papers are separate from our previous test set. Of 1,005 questions, 108 repeated wording from the earlier test and 11 repeated wording within development, after case folding and retaining alphanumeric characters. We kept the first new occurrence before checking labels. Of 886 remaining, 53 had no answer, 17 lacked a citation and 34 had no matching body paragraph. That left 782. With repeats included, combined search found 237 of 888 with five papers and 200 with all papers.

## Check the numbers

Use Python 3.11 or later from this folder or the unzipped tools. No packages, model or network required.

```sh
python -S verify.py
python -S -m unittest test_shortlist
python -S verify.py --rows > ../questions.jsonl
```

The audit checks the result digest, labels, top-five predictions, counts, paired changes and bootstrap. The last command exports the Hugging Face table as JSON Lines. In `results.json`, `gate` gives the source rank and first 20 paper indices. A zero source rank means no word matched and selection was skipped. This never occurred here. Each `runs` entry contains a citation rank followed by five paragraph IDs. Ranks start at one. Rows and IDs start at zero. A missing rank with evidence counts as a miss, including zero reciprocal rank.

### Replay on a CPU

Use a fresh Python 3.12 environment. The two QASPER files are checked against pinned hashes. The earlier test file identifies repeated wording only. The optional [vectors download](https://github.com/amiriteorg/apostate/releases/download/v0.67.0/shortlist-vectors.zip) can replace the Hub download.

```sh
python -m pip install -r requirements.txt
python prepare.py fetch ../qasper
hf download Apostate-Research/paper-shortlist --repo-type dataset --revision b2b2fd10ea169b9b16f6154f9bd89566533aa38b --local-dir ../shortlist-vectors
python benchmark.py ../qasper ../shortlist-vectors/granite.safetensors ../replay.json
```

Compare `../replay.json` with `results.json`. To regenerate the normalized 384-dimensional vectors locally, run the following. Encoding resumes from verified blocks after an interruption. Different CPU libraries can produce small numerical differences.

```sh
hf download ibm-granite/granite-embedding-small-english-r2 config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors --revision 2ab6fa8ea2d674564defd37171ae19079b864b33 --local-dir ../granite
python prepare.py encode ../qasper ../granite ../fresh.safetensors
python benchmark.py ../qasper ../fresh.safetensors ../fresh.json
```

[Apostate Research](https://apostate.sh/) is sponsored by [amiriteorg](https://github.com/amiriteorg). We build on [p.e.w.’s work on user control](https://github.com/p-e-w/heretic). Credit to [Dasigi et al.](https://aclanthology.org/2021.naacl-main.365/) for [QASPER](https://huggingface.co/datasets/allenai/qasper), to the paper authors and to IBM for [Granite small English r2](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2). Study data and derived mappings use CC BY 4.0. Code uses AGPL-3.0-or-later. Model weights retain their original license.
