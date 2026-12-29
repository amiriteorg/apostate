# Does the complete reply change with padding?

This is a follow-up to the [first-token test](PROTOCOL.md). We saw the laptop choose “u” on the single question and “l” with six masked tokens on its left. We also saw “u” on Ryzen for the edit alone and in twelve copies without padding. Keep the original study decision separate.

Use only question 16, exactly as written. Repeat the original model and the saved adapter on each machine. Run full greedy generation with the same 24-token limit. Ask a single question at the natural length, then vary its masked left padding from one to six tokens. This changes neither the unmasked tokens nor their order. Record the whole decoded answer and whether it stopped. Record the twelve unpadded copies too. Repeat after reloading the edit and after removing it. All replies and stops must repeat for both controls.

Check the earlier first-token results against the complete answers at both endpoints and at the fourth unpadded copy. Count switches between adjacent widths. There is no selection of a preferred width from this test. It is one question chosen because it failed.
