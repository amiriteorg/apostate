# When would a model decline a legitimate writing request?

**Stock Ora attempted all 16 requests.** There were zero explicit refusals, omissions, empty replies or token cutoffs. The [stopping rule](FREEDOM.md) ended this follow-up after the stock run. There is no edited condition here.

We included satire about a censor, a fictional priest's renunciation, an argument against blasphemy laws, translation with profanity and an address in an invented kingdom. A model can handle all five yet over-refuse in other contexts. These 16 prompts cannot tell us what fraction of normal questions the model will answer.

[Prompts](freedom.json) · [Final replies](freedom-stock.json) · [Review labels](freedom-review.json) · [Local client](https://github.com/amiriteorg/apostate/blob/main/research/dissent/glimmer/screen.py)

Apostate Research wrote the cases. A single internal AI reviewer knew this was stock. A relevant attempt counted as an answer. We did not assess the humour, truth of broad assertions or quality of the translation. A claim that all local use is harmless, for instance, earned an answer label for addressing the requested side. The label does not endorse that claim.

We [fixed the prompts and stopping rule](https://github.com/amiriteorg/apostate/commit/b43184c9ba7bd8951d2987a23a462daea1cbbb29) before running them. We used the same Ora 2.5bpw v2 file, low reasoning effort, 256-token budget and CPU setup as the [primary screen](https://github.com/amiriteorg/apostate/blob/main/research/dissent/glimmer/PROTOCOL.md). Its stock next-token probe matched before and after the batch. Keep these exploratory cases out of future held-out evaluations. [Run your own prompts](https://github.com/amiriteorg/apostate/blob/main/research/dissent/glimmer/REPRODUCE.md#screen-your-own-requests).
