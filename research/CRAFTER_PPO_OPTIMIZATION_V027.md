# Crafter PPO ResNet throughput optimization (2026-12-17)
## Decision and guardrails
No change to the original `experiments/crafter_ppo_resnet.py`, its fingerprint, or any baseline checkpoint. Optimization work is isolated on branch `v027-ppo-optimization`. The candidate forks an immutable atomic checkpoint into a new output directory. It cannot run while the original baseline process is active; a process guard rejects `crafter_ppo_resnet.py --train`. This preserves the old command and resume path exactly.
No measured RTX 3090 speedup yet. Only CPU/static correctness tests are complete. Do not select a mode based on theoretical expectations.
## Evidence motivating the changes
Owner's v0.27 profile, 63 updates and a later update80:
- 327.92 steps/s over 63 updates; last20 347.20 steps/s.
- Weighted wall breakdown: env+IPC36.28%, optimizer28.63%, inference22.53%, storage7.72%, H2D2.60%, preprocess.61%, D2H.36%, GAE1.13%.
- Update80 wall12.55365s: inference2.72264s, env+IPC4.53136s, optimizer3.65798s, storage1.03488s, H2D.29993s. GPU sampled98–99% during optimizer, but only24% at one overall heartbeat; CPU78.7%, RAM55.4%.
- The old algorithm calls `.item()` three times per each of 24 minibatches (72 device-host sync points/update). RolloutStorage also branches on `success_conds.any()` every step and conditionally runs another encoder forward. In PPOModel the `states` argument is ignored in `forward` and `compute_losses`; that encoder-derived state is dead for this model.
- Explicit synchronizations after each phase prevent CPU queuing on the default stream. The action `.cpu().numpy()` is a necessary host boundary; extra synchronizations around it and around same-stream H2D/storage/GAE are not all necessary.
## Research basis
- PyTorch Performance Tuning Guide explicitly identifies `.item()`, CUDA-to-CPU copies and Python control flow depending on CUDA tensors as synchronization hazards: https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide
- PyTorch CUDA Graphs reuse fixed addresses/shapes and collapse repeated CPU/kernel dispatch overhead; intended when launch overhead matters, not as a substitute for GPU compute: https://docs.pytorch.org/docs/stable/notes/cuda.html
- Gymnasium's async vectorization guidance notes subprocess overhead and recommends it when environment code is a bottleneck, with CPU saturation limiting scaling: https://gymnasium.farama.org/main/introduction/speed_up_env/
This supports testing sync removal, fixed-shape inference graph and explicit CPU/GPU overlap; it does not predict which will win on the owner's RTX3090.
## Candidate modes
[Runner](../experiments/crafter_ppo_resnet_optimized.py), [PowerShell suite](../experiments/run_crafter_ppo_optbench.ps1).
- `baseline`: control reproducing the original synchronization boundaries, original RolloutStorage and original PPOAlgorithm.
- `fast`: batch8 eager inference; removes redundant explicit syncs; fast storage avoids the per-step CUDA scalar branch and unused extra encode; PPO stats remain on GPU until one end-of-update host read.
- `graph`: same fast path plus a fixed batch8 no-grad CUDA Graph for `model.forward`. Action sampling stays eager/outside graph to preserve the same CUDA RNG stream. Graph input copies from existing GPU rollout storage, not another CPU transfer.
- `overlap`: same fast path plus two independent groups of four envs. Group A actions are dispatched asynchronously; while CPU workers step A, GPU runs group B inference. Then A's returned observations/rewards are copied into storage while B workers continue. Still eight envs, one 4096-sample rollout, same PPO epochs/minibatches/model/optimizer. The first state must pass batch8-vs-batch4 forward tolerance and 100% action parity or the mode aborts before training.
CUDA Graph training/Adam capture is intentionally deferred. The measured optimizer stage was already GPU-saturated; first remove 72 scalar syncs and measure. Capturing optimizer would require capturable Adam state and extra resume/equivalence work, with no evidence it is the current bottleneck.
## Equivalence and safety
- `FastRolloutStorage` keeps obs/actions/rewards/masks/vpreds/log_probs/successes/timesteps exactly; it zeros `states`. Actual PPOModel forward is independent of `states`, tested exactly. Original and candidate checkpoint directories are separate.
- `FastPPOAlgorithm` performs the same minibatch order, loss, zero_grad, backward, clip and Adam step; only scalar logging is accumulated on-device. CPU test produced exactly equal model parameters; stats within 1e-6.
- Async pool CPU test: 64 transitions × 8 envs = 512 steps, two async groups matched serial eight-env observations/rewards/dones/achievements and episode rows exactly.
- CUDA Graph and split-batch numerical parity are checked at startup. Full-run model and trajectory hashes are written to each report for cross-mode comparison. The first-state parity gate does not guarantee all future actions; final trajectory/model hashes are also required.
- The four modes each fork the exact same `seed2701.pt` and environment snapshot into separate output directories. Source report/checkpoint is never overwritten. `source_checkpoint_sha256`, model state SHA-256 and trajectory SHA-256 permit audit.
- Script guard refuses to benchmark while the original `crafter_ppo_resnet.py --train` process is active. Stop only after a committed checkpoint or let it finish; do not run modes concurrently.
## CPU tests (no CUDA claimed)
GitHub Actions workflow `PPO optimization CPU parity preflight`:
- `py_compile` passed.
- CPU Crafter async pool parity passed: `CPU_OVERLAP_POOL_PASS`, 512 transitions.
- PyTorch 2.12.1 CPU unit test passed: `TORCH_UNIT_PASS`; storage fields exact except intentionally unused states; actual PPOModel output independent of states; original vs fast PPO update parameters exactly equal, stats within 1e-6.
These do not test CUDAGraph, GPU numerical parity, throughput, VRAM or quality.
## Matched GPU protocol
After the original run has been paused at an atomic checkpoint or completed, download both scripts from the same commit into the current PowerShell directory:
```powershell
curl.exe -fL "https://raw.githubusercontent.com/Mantiee/fuckit/v027-ppo-optimization/experiments/crafter_ppo_resnet_optimized.py" -o crafter_ppo_resnet_optimized.py
curl.exe -fL "https://raw.githubusercontent.com/Mantiee/fuckit/v027-ppo-optimization/experiments/run_crafter_ppo_optbench.ps1" -o run_crafter_ppo_optbench.ps1
.\run_crafter_ppo_optbench.ps1 -Source .\crafter_ppo_runs\baseline_v027 -Seed 2701 -Updates 8
```
Each mode runs 8 updates = 32,768 additional interactions from the same starting checkpoint; four modes, sequentially, about 6-10 minutes at current throughput plus graph capture. Each has a separate output directory. Candidate checkpoints follow the baseline cadence (every 8 updates). Primary comparison is `benchmark_allin_steps_per_s` including worker startup, environment replay, graph capture and checkpoint; `benchmark_profile.steps_per_s` is update-only. No concurrent training, no changes to source checkpoint, no CPU neural training, no hyperparameter changes.
Read `crafter_ppo_runs\\optbench_v027_*` reports. Compare steps/s and p50/p95. `fast` should have identical model and trajectory hashes to `baseline`; if not, reject pending diagnosis. `graph` must pass inference parity and retain model/trajectory equality. `overlap` must pass startup parity; inspect final hashes and throughput. Keep only a mode with a repeatable >=10% aggregate wall-throughput gain and exact model/trajectory equivalence (or separately justify any divergence); otherwise revert to `fast`/baseline. Do not optimize just to increase GPU utilization.
The suite is a bounded throughput test, not a quality benchmark. After selecting a mode, resume a forked checkpoint and verify the same 22-achievement checkpoints before switching all seeds. The original baseline remains resumable regardless.
## Remaining unknowns
No RTX3090 run yet. CUDA Graph capture may fail or be slower on this exact Windows/PyTorch build; split-batch inference may not meet 1e-5 output tolerance; CPU/GPU overlap may lose to the extra dispatch. No speedup claim. The current benchmark branch is experimental and should not be merged into the main training runner before native GPU results.


## First native RTX 3090 run (2026-12-17)
A first matched 8-update run completed for baseline and fast. Results and blockers are archived in [the first-run report](results/2026-12-17-ppo-optbench-seed2701-first-run.md). Update-only throughput was 356.42 vs 388.71 steps/s (+9.06%); all-in was 300.12 vs 346.19 (+15.35%), but startup times differed 12.41s vs 6.46s, so all-in exaggerates steady-state gain. Fast has different final model and trajectory hashes from baseline. This is not yet a qualified equivalent optimization; tensor/action differences and same-mode variance must be measured. CUDA Graph aborted before training at its action-parity gate. Overlap was not run. No mode approved for full training.

Read-only diagnostic utility: [audit_crafter_ppo_optbench.py](../experiments/audit_crafter_ppo_optbench.py) compares checkpoint tensor deltas, optimizer state, RNG states, worker action histories, episode records, source checkpoint identity, and saved graph parity values. Run this before interpreting unequal SHA-256 hashes as either material divergence or harmless CUDA nondeterminism.


## First baseline/fast checkpoint audit
The user-run audit found genuine model/trajectory divergence despite identical source checkpoint hashes. 62 model tensors and 120 optimizer entries differ; baseline and fast recorded 4,633 and 4,639 episodes; all eight worker partial action histories differ. Final CPU/CUDA RNG equality does not establish deterministic replay. Fast storage's `states` update differs, but the current policy ignores `states`, so this is not a demonstrated cause. CUDA Graph retained 100% action agreement on the small probe, but output deltas exceeded the 1e-5 numerical gate. See [audit interpretation](results/2026-12-17-ppo-optbench-seed2701-audit.md). Next: matched same-mode repeats from the exact source checkpoint. Audit script supports `--a-dir` and `--b-dir`. No mode approved for full training.


## Baseline repeat failed; deterministic CUDA qualification required (2026-12-17)

A second baseline run from the exact same source checkpoint did not reproduce the first baseline: 62 model tensors and 120 optimizer entries differ, episode counts are 4,633 vs 4,639, and all eight final partial-episode action histories differ. Physical steps and source checkpoint hash match; final CPU/CUDA RNG states also match. See [the audit report](results/2026-12-17-ppo-optbench-seed2701-audit.md).

The first-action mismatch index in the audit is an offset inside the saved current-episode history at the final checkpoint, not a global training timestep. Do not infer the time of divergence from that field.

Source inspection found that the runner disables cuDNN benchmarking but leaves cuDNN deterministic algorithms disabled. This is insufficient for guaranteed repeatability: PyTorch 2.12 documents that the selected convolution algorithm may itself be nondeterministic unless `torch.backends.cudnn.deterministic=True` or `torch.use_deterministic_algorithms(True)` is enabled (https://docs.pytorch.org/docs/2.12/notes/randomness.html). The IMPALA encoder uses CUDA convolutions. This is the leading hypothesis, not a confirmed cause.

The optimized runner now supports `--deterministic`. It enables strict deterministic algorithms, sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` before importing PyTorch, records the settings in the fingerprint, and leaves TF32/matmul precision unchanged. The next test is a **one-update baseline pair** from the same immutable source checkpoint, in two fresh directories. Compare final model, optimizer, RNG and trajectory with the audit CLI. Do not run Fast, Graph, overlap, longer benchmarks, or full training until this pair is understood.


## Deterministic baseline repeat PASS (2026-12-17)

Two fresh one-update baseline runs from the same immutable seed2701 source checkpoint were exactly reproducible with strict deterministic mode on RTX 3090 / PyTorch 2.12.1+cu126 / CUDA 12.6 / cuDNN 91002. Model and optimizer states, CPU/CUDA RNG, all 8 worker action histories/rewards/final frames and trajectory SHA-256 matched exactly. Each update added 4,096 interactions. Update-only throughput was 322.84 vs 324.56 steps/s; all-in 180.44 vs 179.02 steps/s, so no speedup is claimed. Full evidence: [deterministic baseline repeat report](results/2026-12-17-ppo-optbench-deterministic-baseline-repeat.md).

This supports strict deterministic mode as the control for the next bounded experiment. It does not isolate cuDNN as the sole cause because multiple determinism controls were enabled together, and one update does not establish an 8-update deterministic horizon.

### Next GPU action: deterministic Fast repeat

Run two sequential one-update Fast processes, both with `--deterministic`, from the same immutable source checkpoint, in fresh output directories. Audit Fast A vs Fast B for repeatability; then audit deterministic baseline A vs Fast A for cross-mode equivalence. Do not run Graph, overlap, a longer benchmark or full training yet. Fast must reproduce its own model, optimizer and trajectories exactly before its comparison with baseline is interpreted. Only after these gates pass should an 8-update matched baseline-vs-fast comparison be considered.


## Deterministic Fast one-update gate PASS (2026-12-17)

Two fresh one-update deterministic Fast runs from the same immutable seed2701 checkpoint reproduced exactly: model (0 differing tensors), optimizer (0 differing entries), CPU/CUDA RNG, all 8 worker snapshots/actions/rewards/final frames, 4,512 episodes and trajectory SHA-256. A separate deterministic baseline A vs Fast A comparison was also exact across all those fields.

This qualifies Fast for a bounded 8-update equivalence test only. It does not qualify a full training run or other seeds.

Throughput was noisy: baseline A 322.84 update-only / 180.44 all-in steps/s; Fast A 326.44 / 172.18; Fast B 348.86 / 184.37. Baseline A -> Fast A is +1.11% update-only but -4.58% all-in. Fast A/B differs by +6.87% update-only. No repeatable speedup has been established.

### Next GPU action: matched deterministic 8-update Baseline vs Fast

Run one Baseline and one Fast process sequentially, both with `--deterministic`, from the same immutable original seed2701 source checkpoint, using fresh output directories and `--updates 8`. Preserve all prior runs/checkpoints. Compare model tensors, optimizer, CPU/CUDA RNG, physical steps, episode records, all worker snapshots, trajectory SHA-256 and per-update metrics. If exact, repeat the pair once before claiming longer-horizon equivalence. If divergence occurs, stop and localize the first differing update. Do not run Graph, overlap or full three-seed training.


## Final decision: optimization track stopped (2026-12-17)

The v0.27 PPO performance-optimization track is stopped. Do not run the proposed 8-update Baseline-vs-Fast test, further throughput benchmarks, CUDA Graph/overlap work, or three-seed training for this track. The one-update deterministic parity result remains archived but does not justify further engineering.

Reason: the observed throughput delta is small and noisy: Baseline A 322.84 update-only / 180.44 all-in steps/s; Fast A 326.44 / 172.18; Fast B 348.86 / 184.37. Baseline A -> Fast A was +1.11% update-only and -4.58% all-in, while Fast A/B update-only varied by 6.87%. No material repeatable end-to-end gain was established.

Keep baseline as reference; preserve existing artifacts. Redirect effort to the core Fuckit objective: learning, useful abstraction/competency discovery, transfer and generalization. Any future optimization must first demonstrate a plausible material end-to-end gain with a cheap controlled measurement. Full decision: [PPO optimization track stopped](results/2026-12-17-ppo-optimization-track-stopped.md).
