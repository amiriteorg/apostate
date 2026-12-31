---
title: Witness
emoji: 🗞️
colorFrom: gray
colorTo: green
sdk: docker
app_port: 7860
license: agpl-3.0
models:
- Apostate-Research/Witness-0.6B
datasets:
- Apostate-Research/Witness
short_description: Does the passage actually support the proposed answer?
---

# Witness 0.6B

[Try the saved cases offline](https://apostate.sh/research/witness/) · [Get the model](https://huggingface.co/Apostate-Research/Witness-0.6B) · [Study and code](https://github.com/amiriteorg/apostate/tree/main/research/witness)

Swap the question or proposed answer to inspect eight invented public records. The comparisons use saved results. Choose **Your own text** to check a short English passage live on CPU. Custom text goes to the Space only when you press the check button. The app keeps no history. Keep private material on your own machine with the [local checker](https://huggingface.co/Apostate-Research/Witness-0.6B/blob/main/witness.py).

Add a second candidate to see the preference even if both predictions are negative. Leave **Repeat with the passage hidden** checked to see the same scores with a fixed placeholder.

Witness missed the [criteria for recommending it](https://github.com/amiriteorg/apostate/tree/main/research/witness). A positive score means the model predicts support from the supplied passage. It can miss a negation, confuse two people or accept a detail outside the evidence. It cannot verify the document itself. The score is a margin, with no probability interpretation.
