# PPO deterministic baseline repeat - seed 2701

Date: 2026-12-17
Branch: `v027-ppo-optimization`
Runner/audit revision: `2ff72a1f312ff1d321c21f0f4ff9c8e3420f9529`
Evidence: user-provided console output; two fresh processes and output directories.

## Setup

- Source run: `crafter_ppo_runs/optbench_v027_baseline`
- Source checkpoint: same seed 2701 checkpoint for both runs; audit reports `source_checkpoint_sha256_equal=true`.
- Run A: `deterministic_v027_baseline_a`
- Run B: `deterministic_v027_baseline_b`
- Mode: baseline; one PPO update per run; 8 persistent simulator workers.
- Hardware/software: RTX 3090 24 GiB; PyTorch 2.12.1+cu126; CUDA 12.6; cuDNN 91002.
- Determinism config printed by both processes: `torch.use_deterministic_algorithms(True)`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`; TF32 remained enabled.

## Result

| Check | Result |
|---|---:|
| Source checkpoint SHA-256 equality | PASS |
| Model state | Exact; 0 differing tensors |
| Optimizer state | Exact; 0 differing entries |
| CPU RNG state | Exact |
| CUDA RNG state | Exact |
| Physical steps | 1,007,616 in both |
| Completed episodes | 4,512 in both |
| Worker snapshots | 8/8 exact |
| Worker action histories | 8/8 exact |
| Worker rewards and final frames | 8/8 exact |
| Trajectory record SHA-256 | `376d600d55670b43d0165caf5be3553234bc25c17b67d6b1ead4d9ce3406a45f` in both |

Each update added 4,096 environment interactions. The two audit records have identical trajectory hashes.

## Throughput and resource observations

| Metric | Run A | Run B |
|---|---:|---:|
| Update-only throughput | 322.84 steps/s | 324.56 steps/s |
| All-in throughput | 180.44 steps/s | 179.02 steps/s |
| Update wall time | 12.687 s | 12.620 s |
| Peak allocated VRAM | 4,339.30 MiB | 4,339.30 MiB |
| Peak reserved VRAM | 7,462 MiB | 7,462 MiB |

The update-only difference is about +0.53% for B; all-in differs by about -0.79%. This is not evidence of a speedup. GPU sampling showed approximately 98% utilization during the PPO optimizer stage; rollout/startup samples were lower. Eight workers initialized successfully.

## Interpretation

**PASS: one-update deterministic baseline repeat.** Under the strict deterministic configuration, the two fresh baseline processes reproduced model weights, optimizer state, RNG states, all eight saved worker trajectories and the aggregate trajectory hash exactly. This is a material improvement over the previous non-deterministic 8-update baseline repeat, where 62 model tensors and 120 optimizer entries differed and trajectories diverged.

This supports using strict deterministic mode as the control configuration for the next bounded experiment. It does **not** isolate cuDNN as the sole cause: `cudnn.deterministic`, `torch.use_deterministic_algorithms` and `CUBLAS_WORKSPACE_CONFIG` changed together. No single-factor ablation has been run. Nor does a one-update pair establish reproducibility over an 8-update horizon or across software/hardware versions.

PyTorch 2.12 documents that `cudnn.benchmark=False` alone does not guarantee deterministic convolution results; the selected algorithm itself may be nondeterministic unless `cudnn.deterministic=True` or `torch.use_deterministic_algorithms(True)` is enabled. Strict deterministic operations can be slower. Source: https://github.com/pytorch/docs/blob/site/2.12/notes/randomness.md

## Decision and next experiment

- Baseline deterministic one-update gate: **PASS**.
- Fast, CUDA Graph and overlap: **not approved**.
- Full three-seed training: **not approved**.
- Next: run two separate one-update `fast` processes, both with `--deterministic`, from the same immutable seed2701 source checkpoint. First compare Fast A vs Fast B for repeatability. Then compare deterministic baseline A vs deterministic Fast A for cross-mode equivalence.
- Keep runs sequential, use fresh output directories, and do not alter the source checkpoint or training hyperparameters.
- If Fast repeats itself but differs from baseline, isolate the implementation difference. If it fails to repeat itself, investigate the Fast path before any cross-mode performance claim.
- Only after this gate passes should an 8-update deterministic baseline-vs-fast comparison be considered.

No full training or optimization mode is approved by this result.
