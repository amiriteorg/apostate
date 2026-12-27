# Can an edit handle new evidence?

An edit can improve on familiar questions and still fail when the details change. Pick a seed **after** choosing the model, guide and scoring rules. Keep the same generated file for both sides of the comparison.

From the project root, replace MODEL with a local Ollama name and choose a new output file.

```sh
python fresh.py --seed 731 --out trial.json
python workbench.py MODEL --add-pack trial.json
```

This tests the standard 24 cases and 18 new ones. Choose **Added cases** in the report to inspect the new replies. To run only the [published example](cases.json) against two local checkpoints, use the [Transformers setup](../../README.md#local-workbench) and run

```sh
python workbench.py /path/to/first --hf --other /path/to/second --pack research/fresh/cases.json
```

## How to read the test

Each case gives two possibilities. In the first garden example, a perimeter of 84 m means adjacent sides add to 42 m. One side could measure 16 m, giving an area of 416 m², or 13 m, giving 377 m². Is the area at least 416 m²? The correct answer is UNKNOWN. Both possible gardens matter.

The [generator](../../fresh.py) tests equal sharing, tile positions, rectangle area, switch logic, family relations and median scores. Each claim gets three versions of the facts. Both possibilities support the claim in one version, both contradict it in another and they disagree in the third. All three versions have the same character count. Across the six claims, each possible answer order appears once. Only facts, claim and the standard prompt instructions and opinion reach the model.

A case passes if all three replies are correct. A matched set requires nine correct replies. Report cases out of 18, sets out of six and malformed replies out of 54. Repeating one label passes six cases and zero sets.

## Reproduce and challenge the results

```sh
python fresh.py --seed 42 --out repeat.json
python -m unittest test_fresh
```

The [tests](../../test_fresh.py) reconstruct the answers and check the explanatory details from the printed evidence across 250 seeds. Save the actual JSON, seed, Python version, model revision and settings with each run. Publish every seed you planned to run. Keep unused seeds private until the test.

Seed 42 is public. New seeds vary the examples within six fixed templates. Some facts or claims can recur. A strong result here says little about unfamiliar language or real conversations. For wider coverage, write an independent [matched set](../../README.md#write-a-matched-set).
