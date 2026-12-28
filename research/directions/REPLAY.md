# Does a result travel with the edit?

28 December 2026 · Follow-up fixed after observing the main 4B results, before replay

We saw three short answers change on the RTX 5070 Ti laptop with separate directions. On the Ryzen CPU independently fitted directions left those answers unchanged. The two fits differ slightly. The unedited short answers matched.

Copy the laptop's saved directions to the CPU privately and verify their SHA-256 against the [laptop record](q4-gpu.json). Keep the [eight conditions](PROTOCOL.md), cases, precision, batching and CPU software fixed. Rerun all eight on the Ryzen using the exact laptop centre and directions, without fitting again. The random control uses the laptop centre and the same CPU seed. Keep this check separate from the main results.

1. Require the new CPU original to match the first CPU original exactly. Repeat the zero, reload and removal checks.
2. On the 36 short answers compare the separate-direction replay with each initial run. Report all changed replies, including the three already identified. Check the 54 classifications separately.
3. Holding runtime fixed isolates the effect of replacing the fitted edit. Holding the edit fixed compares two execution environments. We cannot separate hardware, operating system and runtime effects from that second comparison. This is a one-way check. Neither the decision rules nor the fit can change.
