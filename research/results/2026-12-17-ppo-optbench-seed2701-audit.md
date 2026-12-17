# PPO optbench seed 2701 audit interpretation

Date: 2026-12-17
Input: user-provided output of \`experiments/audit_crafter_ppo_optbench.py\`.
Compared runs: \`optbench_v027_baseline\` vs \`optbench_v027_fast\`.
Source checkpoint SHA-256: identical in both reports.

## Findings

- Both modes completed 8 updates and 32,768 environment interactions (1,003,520 -> 1,036,288 physical steps).
- 62 model state tensors differ. The largest parameter difference is in \`enc.dense.layer.weight\` (max abs 0.05263, mean abs 0.00413). Value-normalizer running statistics also differ.
- 120 optimizer state entries differ.
- Final CPU RNG states are equal; final CUDA RNG states are equal. This does not prove that the runs consumed identical random values at corresponding points, nor does it prove determinism.
- Episode counts differ: baseline 4,633; fast 4,639.
- All eight workers' saved partial action histories differ. The reported \`first_action_difference\` indices are offsets into each saved partial episode history, not global rollout timestep zero.
- Trajectory hashes differ.

This is genuine trajectory/model divergence, not merely a hash-format discrepancy. It is not evidence by itself of a quality regression, because only one baseline/fast pair was run and no independent quality evaluation was performed.

## Code inspection

The current fast storage implementation does not reproduce the original achievement-conditioned \`states\` update. It zeroes \`states\` instead. However, the pinned current \`PPOModel.forward()\` ignores the \`states\` keyword, and the existing unit check explicitly verifies policy-output independence from \`states\`. Thus this storage difference is a latent contract difference but is not a supported explanation for the observed current-model action divergence. Do not claim it caused these results.

The fast PPO update preserves the loss and optimizer operations; it changes loss-statistic collection from repeated \`.item()\` calls to detached tensors accumulated and reduced at the end. No direct mathematical change to gradients is apparent from source inspection.

Both baseline and fast rollout branches call the same \`model.act()\` path. The current evidence therefore does not isolate a code-level cause. CUDA/cuDNN nondeterminism is plausible but remains unproven.

## CUDA Graph gate

The saved Graph probe has:
- action agreement: 1.0 (100%) on the tested batch;
- max absolute difference: latents 3.8544e-4, policy logits 7.8917e-4, value predictions 5.4300e-5;
- configured numeric threshold: 1e-5.

The gate failed because numeric differences exceeded 1e-5, despite exact action agreement on that small sample. The prior exception text incorrectly described this as an action-parity failure. The message has been corrected. Graph remains unqualified; do not simply relax the threshold based on eight observations.

## Next discriminating experiment

Run a second baseline and second fast benchmark from the exact same immutable source checkpoint, with fresh output directories and the same 8-update budget. Compare baseline vs baseline-repeat and fast vs fast-repeat using the updated audit script's \`--a-dir\` and \`--b-dir\` arguments.

Interpretation:
- If same-mode repeats diverge comparably, investigate GPU kernel nondeterminism and add a deterministic-algorithms diagnostic.
- If each mode reproduces itself but baseline and fast differ, isolate the fast implementation's execution differences.
- If both same-mode pairs are stable and cross-mode deltas are tiny, evaluate a larger matched run before approving fast.

No optimized mode is approved for full training. Do not start the three-seed run yet.
