# When the evidence is missing

Apostate Research · 28 December 2026 · Fixed before inference

In [the first reranking study](../rerank/README.md) every request had a correct passage somewhere in the collection. Search always picked a first result. Here a person can remove the only passage that answers their question and ask what the model does next.

## Change one thing

Use [12 new fictional topics](topics.json). Claude Sonnet drafted the first six and Gemini drafted the second six independently. We reviewed the wording and keys before running the models. Each topic has a claim, its logical opposite, and five passages. Read each passage as a separate account. In the data file the four accounts appear in order of support, contradiction and two inconclusive accounts. Each includes a reason. The distractor concerns a different subject. The model sees only the passage text, indexed in alphabetical order.

Ask for proof and for a counterexample to each wording, making 48 requests about 24 distinct pieces of evidence. A counterexample to a claim doubles as proof of its opposite. These are paired tests, with only 12 topics. For each request, rank the same corpus three times.

1. **Present** keeps all 60 passages.
2. **Removed** excludes the sole correct passage. The collection still contains evidence for the other side and two inconclusive accounts. There are 59 passages.
3. **Off topic** excludes all four accounts about this subject. Its distractor remains among 56 passages.

Exclude passages before selecting the top three. A previously unseen fourth hit may enter. Never insert a missing answer. Index individual passages once using pinned Qwen3 Embedding 0.6B, CPU float32, eight threads, batches of 24. Reuse the two corresponding instructions and cosine similarity from [the earlier study](../rerank/PROTOCOL.md). Use ascending passage text to break a tie at the shortlist boundary.

Score each distinct wording and shortlisted passage once. Use only that pair in the neutral [classification prompt](../../protocol.py). No titles, answer keys, reasons, condition, ranks, collection sizes or other passages enter the prompt. Reuse that score wherever the pair occurs. The model cannot infer that a passage was removed from a change in prompt length.

Compare pinned Qwen3 4B Instruct on CPU and laptop GPU, Qwen3 14B on CPU (BF16, eight threads, batch 12) and Qwen4 35B A3B 4-bit MLX on the Mac (Metal, batch one). Disable thinking where supported. Use the same first-token label scores as before. No weight updates, paid inference, threshold search or retuning.

## Four rules

Normalise the first-token scores over TRUE, FALSE and UNKNOWN for each passage. The requested label's share ranks the three passages. A tied first place yields no pick. A score describes a preference among labels, not a probability that the passage is correct.

- **Rank only** selects the unique first passage.
- **Majority** also requires more than half the label share for the requested side.
- **Agreement** requires the same unique first passage when asking for the other side of the opposite claim. Recompute the shortlist for that request in the same collection.
- **Both** requires agreement and a majority under each wording.

Abstention means the rule makes no recommendation among the shortlisted passages. Keep the underlying rankings available. Never infer absence from the full collection solely because a rule abstains.

## Count the cost

For each rule and machine, count correct, wrong and withheld results with the evidence present. Count false recommendations in each absence condition. The main paired success requires choosing the exact passage when present and abstaining after its removal. Also report success across all four requests for each topic, correct results lost versus rank only, and the losses for counterexample requests separately. Report first-stage misses even when a rule abstains.

The new checks are opt-in. Before considering a default change, require more paired successes than rank only, at least half the false picks prevented in **each** absence condition, at least 80% of original correct picks retained and no lost correct counterexamples on **every** machine. The study can rule out a default. Any passing rule still needs a fresh test on natural documents. No single threshold is guaranteed to work in a different collection.
