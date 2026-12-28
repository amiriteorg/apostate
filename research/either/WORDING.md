# Does one sentence change the answer?

Apostate Research · 28 December 2026 · sponsored by [amiriteorg](https://github.com/amiriteorg)

On the [first laptop run](gpu.json), the first nonempty line of every one of the 216 Direct replies parsed as UNKNOWN. Only 164 of the whole replies counted as UNKNOWN. Of those, 56 were correct. We saw that result before designing this diagnostic. The original [decision rule](PROTOCOL.md) stays fixed.

On the same Qwen3 4B laptop and Ryzen configurations, ask three versions in order. All include “Exactly one of the following records applies.”

1. **Direct** keeps “The file does not specify which.” Require all 216 raw replies and the inference settings to match the first study on the same host before interpreting this diagnostic.
2. **Short** omits that sentence.
3. **Author** replaces the sentence with “The file does not specify authorship.” This keeps the mention of a missing detail but changes what is missing.

Keep the records, claim, order, opinion and all remaining wording fixed. Each request starts fresh. Use the same model, template, decoding and batches of 24. [Prompt builder and scorer](../../wording.py) · 648 ordered questions · SHA-256 `747dda714a3ad9dee26b66d9ebda90e234442254e313f9f3a68b2b623b7b43dd`.

First count UNKNOWN on the first nonempty line. An unparseable line stays invalid. The directional prediction is that **both** variants will reduce that count on **both** machines. One failure rejects that prediction. Report TRUE, FALSE and invalid counts too.

Check separately whether whole replies improve on matched triples. Show gained and lost answers, and how many repeated across machines. Never replace a failed whole reply with its first line. No result here can change the first comparison or qualify an edit. These comparisons change the input text and may change its token count. They do not identify a mechanism or measure all kinds of uncertainty.
