# Deterministic Fast parity - seed 2701

Date: 2026-12-17
Branch: `v027-ppo-optimization`
Runner/audit revision: `7207c8ca067b946096f2bae167b6d28594298796`
Evidence: user-provided PowerShell output and two audit JSON results.

## Protocol

Three one-update runs, sequential, all forked from the same immutable original seed2701 checkpoint:
- deterministic baseline A: `deterministic_v027_baseline_a` (prior report)
- deterministic Fast A: `deterministic_v027_fast_a`
- deterministic Fast B: `deterministic_v027_fast_b`

Runtime: RTX 3090; PyTorch 2.12.1+cu126; CUDA 12.6; cuDNN 91002. All runs enabled `torch.use_deterministic_algorithms(True)`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`; TF32 remained enabled.

## Correctness results

### Fast A vs Fast B

- Source checkpoint SHA-256 equal: true.
- Model state: exact, 0 differing tensors.
- Optimizer state: exact, 0 differing entries.
- CPU RNG and CUDA RNG: exact.
- Physical steps: 1,007,616 in both.
- Episodes: 4,512 in both.
- All 8 worker snapshots: exact seed, episode, action history, reward and final frame.
- Trajectory record SHA-256: identical in both, `376d600d55670b43d0165caf5be3553234bc25c17b67d6b1ead4d9ce3406a45f`.

### Deterministic baseline A vs deterministic Fast A

- Source checkpoint SHA-256 equal: true.
- Model state: exact, 0 differing tensors.
- Optimizer state: exact, 0 differing entries.
- CPU RNG and CUDA RNG: exact.
- Physical steps: 1,007,616 in both.
- Episodes: 4,512 in both.
- All 8 worker snapshots: exact seed, episode, action history, reward and final frame.
- Trajectory record SHA-256: identical in both, `376d600d55670b43d0165caf5be3553234bc25c17b67d6b1ead4d9ce3406a45f`.

**Decision: one-update deterministic Fast repeatability and cross-mode parity PASS.** This qualifies the Fast path for a bounded longer-horizon equivalence experiment, not for production/full training.

## Throughput

All rates are measured for one update, so they are sensitive to runtime noise and worker scheduling.

| Run | Update-only steps/s | All-in steps/s |
|---|---:|---:|
| Deterministic baseline A | 322.84 | 180.44 |
| Deterministic Fast A | 326.44 | 172.18 |
| Deterministic Fast B | 348.86 | 184.37 |

- Baseline A -> Fast A: update-only +1.11%; all-in -4.58%.
- Fast A -> Fast B: update-only +6.87%; all-in +7.08%.

Fast B's higher rate is not a qualified gain because the same-mode repeat shows material run-to-run throughput variation. No repeatable >=10% speedup has been established. Do not select Fast on throughput grounds yet.

## Interpretation and limits

The one-update checks establish exact model, optimizer, RNG and saved trajectory audit equality for the tested source checkpoint and runtime. They do not prove equality over an eight-update horizon, full training, other seeds, or other software/hardware versions. The audit's worker action histories are saved current-episode snapshots; the aggregate trajectory record hash also matched.

No CUDA Graph or overlap result is promoted by this report. Graph remains unqualified because its numeric inference parity gate failed despite 100% sampled action agreement.

## Next experiment

Run a matched **8-update deterministic Baseline vs Fast** pair from the same immutable seed2701 source checkpoint, sequentially and in fresh output directories. Preserve all original and one-update checkpoints. Compare model tensors, optimizer state, CPU/CUDA RNG, physical steps, episode rows, all worker snapshots, trajectory SHA-256 and per-update metrics. No Graph, overlap, full three-seed training or switch of the primary training runner. If the eight-update pair is exact, repeat the pair once before making a longer-horizon equivalence claim. If it diverges, stop and localize the first differing update before further optimization.

No full training or optimization mode is approved by this result.
