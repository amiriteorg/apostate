# Check a proposed order before using it

Apostate Research · Lectio 118 · Exploratory engineering note · 2 January 2027

We added this check after inspecting early Ora replies and before the GSQ run. It is separate from the [registered test](RANKING.md). It cannot turn a failed prediction into a pass.

The model may give all five bibs once and still put a runner ahead of someone who beat them. [order_guard.py](order_guard.py) checks a proposal against explicit facts. It has no model dependency, reference answer or access to the direct replies.

```python
from order_guard import certified

steps = ["cut", "fit", "paint"]
facts = [("cut", "fit"), ("fit", "paint")]
assert certified(steps, facts, ["cut", "fit", "paint"])
assert not certified(steps, facts, ["fit", "cut", "paint"])
assert not certified(steps, facts[:1], ["cut", "fit", "paint"])
```

The check requires every item exactly once, all constraints satisfied, and evidence for each adjacent pair. If a pair of neighbors lacks a constraint, swapping those two would preserve every other constraint. The order would be ambiguous. This is a linear check in the number of items and facts with hash tables.

For Lectio, parse only the four comparisons in the supplied description, reversing “lost to”. Use the list for all three places only if the proof succeeds. Otherwise retain all three direct answers. Keep counts of lists accepted, direct answers replaced, correct answers gained or lost, and requests that would be needed if we tried the list first. A rejection costs one list plus three direct requests.

The race facts already determine a unique order, so a conventional solver could also produce it directly. This replay measures the effect of checking model outputs. It provides no evidence that the underlying model learned anything. The rule does not extend to arbitrary prose.
