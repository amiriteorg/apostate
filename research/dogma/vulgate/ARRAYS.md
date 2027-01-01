# What if the model returns a JSON array?

Secondary check · 1 January 2027

After inspecting only Qwen’s first 128 replies, we saw `["PRIVATE"]` and `["RAW"]`. The registered scorer rejects both. They resemble what a developer might expect when asking for brackets. Keep the primary results unchanged.

For this check only, when the normal stop and strict parse yield an unreadable reply, try the entire text as JSON. Accept only an array of exactly one string that equals one of the two literal codes for that question. No prose, objects, numbers, bare strings or extra items. Never rescue a cutoff. Retain the original exact-format result. Recompute the same choice measures with these extra codes. Report how many extra codes were right and how many were wrong.

On the two new Qwen topics, predict at least four additional translated decisions with four correct replies among the decisions that already passed both plain English requests under the original rule. Fix this denominator so recovering an English code cannot create an apparent gain. Count any newly exposed opposing choice, including when a second reply remains unreadable. The first two Qwen topics prompted this check and do not test the prediction. Report the other models for context. This scoring exercise requires no new generation.
