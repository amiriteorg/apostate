---
title: Concordance
emoji: 📖
colorFrom: gray
colorTo: blue
sdk: docker
app_port: 7860
license: agpl-3.0
models:
- Apostate-Research/Apostate-Concordance-0.6B
datasets:
- Apostate-Research/concordance-sources
short_description: Remove a source and see what the model finds next.
---

# Concordance

Try the question about John M. Martinis and then remove note 27. The encoder offers a different person's birth year. Switch on the full name check or compare the result with a plain lookup.

The Space runs [Apostate Concordance 0.6B](https://huggingface.co/Apostate-Research/Apostate-Concordance-0.6B) on CPU. It accepts short English or Chinese questions about a public archive. The app keeps no search history. Questions go to the server, so please keep private material out of this demo. You can [download the model](https://huggingface.co/Apostate-Research/Apostate-Concordance-0.6B) and build an index of your own notes offline.

The model is experimental. It returned more incorrect matches than the original encoder when the source disappeared. The exact lookup knows the archive structure and can also make mistakes on free-form questions.

[Inspect the held-out results](https://apostate.sh/research/concordance/) · [Get the data](https://huggingface.co/datasets/Apostate-Research/concordance-sources) · [Read the code](https://github.com/amiriteorg/apostate/tree/main/research/concordance)
