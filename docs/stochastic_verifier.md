# Stochastic verifier

Pass a `sampling_uniforms` table of shape `[batch, budget]` to `src.verify.decode`. Sample independent uniforms in `[0, 1)` before decoding. Use the same table in the singleton and speculative calls for a coupled comparison. The default decoder remains greedy.

For each emitted token, the verifier applies a categorical inverse CDF to the target logits at that token's prefix. A draft child is followed when it matches the sampled token. Any other sampled token is emitted and becomes the next anchor. Queries at the same logical output position use the same table entry, including sibling queries on different tree paths. EOS ends that row's emission.

In exact arithmetic this samples the same target conditional distribution at each prefix as sequential decoding. The implementation uses a float64 cumulative sum and picks the first boundary strictly above the draw. The stored uniforms occupy a finite grid, and the target logits and CDF boundaries are rounded. A packed target pass can shift a boundary compared with singleton decoding. If a draw falls between the rounded boundaries, the two runs can select different tokens despite using the same uniform.
