# Faster experiments on local hardware

Keep the slowest step out of the first edit. Try one failure, replay the saved evidence, then send a small batch to the machine that can answer the remaining question.

## Check the code

Run `python lab.py -j 4` from the repository root with Python 3.11 or later. This checks saved replies, source data, the model inventory and offline readers. It makes no model calls. For one test module use `python -BS -m unittest test_dissent_pilot`. Run `python lab.py` for serial discovery and a shared test process.

| Same checkout on Ryzen 9 9950X | Run 1 | Run 2 | Run 3 | Median |
| --- | ---: | ---: | ---: | ---: |
| One job | 23.75 s | 17.65 s | 17.68 s | 17.68 s |
| Four jobs | 4.42 s | 4.14 s | 4.61 s | 4.42 s |

Measured 31 December 2026 with `python -S lab.py -j 1` and `-j 4` in the order 1, 4, 4, 1, 1, 4. A later verification took 8.23 seconds with four jobs. Background load varied. Four jobs run three groups of test modules alongside the reader checks. All six runs selected the same 641 root tests, 18 additional tests and 82 readers. The standard library run skipped 38 optional tests. We also ran the root and Schism suites with model dependencies. These timings measure offline checks only.

## Spend model time once

- **Linux CPU** — Keep one verified copy per model revision. Score saved replies while the other machines generate. For a full Gemma 4 31B run, budget about 58.3 GiB for original weight files alone. Use the [measured BF16 pilot](../dissent/gemma/README.md) to estimate the time and memory for a repeat. Keep large jobs separate.
- **RTX laptop** — Use a [24-prompt smoke test](../diagnosis/README.md) on a cached small model. Batch several comparisons under one model load. Check the result against the CPU before promoting an edit.
- **48 GB Mac** — Reserve one uninterrupted session for [Qwen4](QWEN4.md) or [Cantor](../cantor/README.md). Run one large model at a time. For voice, keep the same recordings and buffer settings. Measure cold start separately from interruption delay.

## When to add capacity

Use `python -BS research/dissent/gemma/capacity.py --runs 1 --hours 8` for one 54-request BF16 study. It includes local file verification, model loading and warm-up. It allows 20% above the observed process peak. Pass `--available-gib` to test another machine’s memory budget. Recheck timing there before planning more runs. This command makes no reservations and sends no jobs.

Run `python -BS research/inquest/capacity.py --runs 1 --hours 8` before loading the [stock 4-bit Gemma text model](../inquest/README.md). Set the number of 160-call sweeps and the actual deadline. The estimate uses the original run on one CPU, with one warm engine and no competing jobs. It leaves 20% above peak resident memory. Allow extra time for setup. For another model or a longer context, time a short sample and measure memory again.

If a run misses the window, try a quieter slot or split independent reports across available machines. If a necessary run still cannot fit, report the exact shortfall, the smallest useful additional machine and the deadline. Request hosted credits only with a measured sample rate and a spending cap. The check runs on demand and never rents hardware.

## Work that can happen while a model is running

Give one person the sources and ask them to write the strongest fair argument on each side. Have someone else judge anonymous replies. Retain the source that might change each judgment. For speech, get permission to keep and share any audio before recording. Reserve fresh speakers for confirmation.

Save the model revision, test revision, runtime, precision, seed, batch size and raw output together. Record queue time, loading, generation and review separately. Invest in the part that repeatedly delays a decision. A faster GPU cannot resolve a missing source or a disputed label.
