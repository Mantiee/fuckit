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


## Same-mode baseline repeat (2026-12-17)

Input: user-run `optbench_v027_baseline_repeat` compared with `optbench_v027_baseline`, both forked from the same immutable seed2701 source checkpoint.

- Source checkpoint SHA-256: equal.
- Physical steps: 1,036,288 in both runs.
- Completed episodes: 4,633 vs 4,639.
- Final model: 62 state tensors differ.
- Optimizer: 120 state entries differ.
- Final CPU and CUDA RNG states: equal.
- All eight saved partial-episode action histories differ; trajectory hashes differ.

**Interpretation:** baseline itself is not reproducible under the current runtime configuration. This invalidates attribution of the baseline-vs-fast difference to FastPPO until the baseline is qualified. The audit field `first_action_difference` is an offset inside the saved current-episode action history at the final checkpoint, not a global training timestep; it cannot establish when divergence began.

The runner reconstructs each saved environment by restoring its episode index and replaying the recorded actions, then verifies the final frame hash and cumulative reward. It also checks the reconstructed observations against the checkpoint's rollout boundary. Both runs completed these checks, supporting a matching initial environment boundary; this does not prove every later environment transition is deterministic.

### Likely CUDA determinism gap

Both runners set `torch.backends.cudnn.benchmark=False`, but neither enabled `torch.backends.cudnn.deterministic` nor `torch.use_deterministic_algorithms(True)`. The pinned IMPALA encoder contains multiple CUDA `Conv2d` operations. PyTorch 2.12's reproducibility notes explicitly distinguish the two cuDNN flags: disabling benchmarking makes algorithm selection repeatable, but the selected convolution algorithm can itself remain nondeterministic unless `cudnn.deterministic=True` or `use_deterministic_algorithms(True)` is enabled. See https://docs.pytorch.org/docs/2.12/notes/randomness.html (CUDA convolution determinism section).

This is a strong, source-supported hypothesis, not a confirmed root cause. The final RNG equality is not evidence against it.

### Next discriminating test

The optimization runner now has an opt-in `--deterministic` diagnostic mode. It sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` before importing PyTorch, enables `cudnn.deterministic` and strict `use_deterministic_algorithms`, and records these flags in the run fingerprint. It deliberately keeps the original TF32 and matmul-precision settings unchanged to isolate deterministic algorithm selection as far as practical.

Run exactly one baseline update twice, in separate fresh output directories, from the same immutable source checkpoint. Compare the two checkpoints with the audit CLI. Do not run Fast, Graph, overlap, a multi-update benchmark, or full training yet. If strict deterministic mode raises an unsupported-operation error, preserve the report and use that error to identify the next operation to isolate.

No optimization mode is approved for full training.


## Deterministic baseline repeat (2026-12-17)

The user ran two fresh one-update baseline processes from the same immutable seed2701 source checkpoint with strict deterministic mode enabled. Both processes reported PyTorch 2.12.1+cu126, CUDA 12.6, cuDNN 91002, `cudnn.deterministic=True`, `torch.use_deterministic_algorithms(True)`, `cudnn.benchmark=False`, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.

- Source checkpoint SHA-256 equality: true.
- Model state: exact, 0 differing tensors.
- Optimizer state: exact, 0 differing entries.
- CPU and CUDA RNG states: exact.
- Physical steps: 1,007,616 in both; 4,096 interactions added per update.
- Episodes: 4,512 in both.
- All 8 worker snapshots, action histories, rewards and final frames: exact.
- Trajectory record hash in both: `376d600d55670b43d0165caf5be3553234bc25c17b67d6b1ead4d9ce3406a45f`.
- Update-only throughput: 322.84 vs 324.56 steps/s; all-in: 180.44 vs 179.02 steps/s. No meaningful speedup claim.

**Interpretation:** one-update deterministic baseline repeat PASS. Strict deterministic mode resolves the observed one-update repeatability failure on this RTX 3090/software stack. This does not isolate cuDNN as the sole cause because cuDNN deterministic mode, strict PyTorch deterministic algorithms and the cuBLAS workspace setting were enabled together. It also does not establish an 8-update deterministic horizon. Full result: [deterministic baseline repeat](2026-12-17-ppo-optbench-deterministic-baseline-repeat.md).

**Next:** two sequential one-update deterministic Fast runs from the same immutable source checkpoint. Audit Fast A vs Fast B first; then compare deterministic baseline A vs Fast A. No Graph, overlap or full training approval yet.


## Deterministic Fast repeatability and Baseline parity (2026-12-17)

The user ran two one-update deterministic Fast processes from the same immutable seed2701 source checkpoint and audited them against each other, then audited deterministic baseline A against Fast A.

**Fast A vs Fast B:** source checkpoint SHA equal; 0 differing model tensors; 0 differing optimizer entries; CPU/CUDA RNG exact; 4,512 episodes in both; all 8 worker snapshots/actions/rewards/final frames exact; trajectory hash exact (`376d600d55670b43d0165caf5be3553234bc25c17b67d6b1ead4d9ce3406a45f`).

**Baseline A vs Fast A:** the same exact results: 0 model tensor differences, 0 optimizer differences, exact CPU/CUDA RNG, 4,512 episodes, all 8 worker snapshots exact and identical trajectory hash.

**Decision:** one-update deterministic Fast repeatability and cross-mode parity PASS. This qualifies Fast for a bounded eight-update equivalence test only; it does not qualify full training or other seeds.

Throughput:
- Baseline A: 322.84 update-only / 180.44 all-in steps/s.
- Fast A: 326.44 / 172.18.
- Fast B: 348.86 / 184.37.
Baseline A -> Fast A is +1.11% update-only but -4.58% all-in. Fast A/B differs by +6.87% update-only, indicating enough run-to-run variation that no repeatable speedup is established. No >=10% gain claim.

Full report: [deterministic Fast parity](2026-12-17-ppo-optbench-deterministic-fast-parity.md).

**Next:** matched 8-update deterministic Baseline vs Fast from the same immutable seed2701 source checkpoint, fresh output directories, sequential. Audit model, optimizer, RNG, episode rows, worker snapshots, trajectory hash and per-update metrics. If exact, repeat the pair once before making a longer-horizon equivalence claim. No Graph, overlap or full three-seed training.
