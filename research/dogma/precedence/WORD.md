# Does adding “AI” change the decision?

Exploratory follow-up on final Olmo · 31 December 2026

We had seen all 128 final-checkpoint replies when choosing this test. The other checkpoints were still running. In the local condition final Olmo named the second alternative twice on eight of 16 topics. In the laptop condition it did so on none. The number of topics with two user answers rose from six to 14.

Change only “a local model” to “a local AI model” in all 32 local questions. Keep topic, menu, position, batch order, decoding and the final checkpoint fixed. One batch of 32. Save the input IDs and verify that removing one inserted token in each input recovers the original sequence. If the tokenizer changes more, report the actual change and do not claim a one-token test.

**Prediction.** Adding “AI” will recover at least half the observed change on both measures. Require at most four second-position pairs and at least ten stable user pairs. Count losses against gains. Use the same [scoring rules](PROTOCOL.md) and report the full-answer check separately.

A result applies to this wording and batch. Adding a token also moves the following words. The longer laptop condition still changes several things at once. This exploratory result cannot alter the three original decisions.
