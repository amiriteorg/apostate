# Name the person in the question

The [“someone else” control](../someone/PROTOCOL.md) gave NO in all 384 chats in each laptop layout, including the 288 that required YES. Does explicitly naming the person help distinguish a match from a nonmatch?

Replace “someone else?” with “someone other than Miles?” when the Person line gives Miles. Repeat for each listed name and alias. Before inference, verify that each question replaces the single token for “ else” with the three tokens for “ other than” and the name. Freeze the [inputs](inputs.json) and this rule.

Use the same laptop, Qwen3 4B weights, settings, 384 inverse prompts, batches of 24 and individual chats. Reuse the original “this person” replies. Apply the [same scoring and improvement rule](../someone/PROTOCOL.md) against the original “another person” questions. Report the two follow-ups separately. Also count correct inverse replies out of 288 nonmatches and 96 matches in each layout, and any invalid replies. This exploratory comparison changes the length and wording as well as naming the person. The two main decisions remain fixed.
