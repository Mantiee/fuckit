# Handoff - 2026-12-16

## Current stage
v0.5 Crafter. All experiments through the parallel-training run finished. No new training requested or started. Full project goal is not achieved; current model is a conventional small recurrent RL controller with a differentiable plasticity mechanism, NOT an evolved full Fuckit organism. v0.4 developmental DNA/tool/culture skeleton is a separate engineering fixture.

Latest run: `experiments/fuckit_v05_parallel_train.py`, seeds 4,5,6; 12 persistent CPU processes, 32 environments, 32768 training interactions per arm/seed, 32 held-out worlds per arm/seed (384 evaluations total across four arms); elapsed 4m50s, reported training 858.25 steps/s.

| Seed | Random | Recurrent | Plastic | Plastic disabled |
|---|---:|---:|---:|---:|
| 4 | 1.5146 | 1.6416 | 1.7518 | 1.2490 |
| 5 | 1.4022 | 1.4966 | 1.8606 | 1.6390 |
| 6 | 1.1790 | 1.6844 | 1.4904 | 1.6639 |

Mean paired plastic advantage: +0.33563 vs random (3/3), +0.09340 vs recurrent (2/3), +0.18360 vs disabling plasticity (2/3). Recurrent mean 1.6075, plastic mean 1.7009, ~5.8% higher. This is inconsistent across seeds; no reliable superiority or breakthrough. Earlier 3 independent seeds with smaller budget also won 2/3, and initial validation's conditional world bootstrap intervals crossed zero. Do not pool differing training configurations as a controlled estimate.

## Performance
Serial-to-parallel frozen-policy parity passed after runtime-only stable creature ordering patch: 481.5 -> 1562.5 steps/s (3.245x), 12 workers, 32 worlds, 160 ticks. 16 workers slightly slower. The latest actual training remains much slower (858 steps/s); training logs show env+IPC+transfer commonly dominates. CPU often ~30-45%, GPU ~10-35%; torch allocated ~22 MiB. No reason to claim full utilization yet. Correctness gate: unchanged actions/observations/rewards/trace for fixed seeds and policy; changing batch/training configuration is a new experiment, not parity with previous learning results.

## Next action (proposed, not implemented)
Do not blindly scale current weak pilot. Research established GPU-native Crafter-like simulators (Craftax, JAX-based) and exact tradeoffs with native Windows/PyTorch CUDA; do not silently substitute JAX/WSL or change domain. Profile existing parallel trainer more finely: worker reset/world-generation versus simulation step versus serialization/copy/transfer, policy and backward; test whether persistent shared-memory batched observation buffers and overlapping independent rollouts improve throughput while maintaining trace parity and unchanged training data distribution. Benchmark meaningful end-to-end train steps/s and quality, not just frozen policy. Consider a much stronger standard RL baseline and a task where lifetime adaptation is actually necessary (latent-rule changes after training, memory and recovery tests). Only after qualification decide which experiment to run. Prioritize a small runnable next module. The user explicitly requested maximum useful compute and diagnostics, no Codex for now.

## Artifacts and gaps
Local user reports/checkpoints: `fuckit_v05_runs/20261216_082741_parallel_train/report.json`, earlier v05 run folders and v04 run folders. Full JSON and model checkpoints are not attached; only console output and scripts accessible. User ran CUDA; assistant container cannot verify CUDA. See EXPERIMENTS.md for prior negative results. No real LLM teacher, lifetime structural growth, ongoing open-ended ecological coevolution, or proven cultural cumulative intelligence yet.

## v0.6 prepared, not run
See `experiments/FUCKIT_V06_SPEC.md`. New CUDA-native online prediction diagnostic with hidden A/B/A vs paired A/B/C, GRU/disabled-plastic and nine classical configurations including a switch-aware mixture. CPU logic smoke passed; classical CPU validation ~65.3%, no neural-training or GPU result. Script `fuckit_v06_adapt.py` delivered to user in chat (exact SHA256 in spec), not yet present in repo. Next single action: user runs `python fuckit_v06_adapt.py` and returns `report.json`; preserve script and results before further changes. This is a separate supervised diagnostic, not Crafter or evolved intelligence. Do not scale unless predeclared gate passes, then replicate only.

## Latest update: v0.6 completed
CUDA smoke PASS and full 3-seed run completed (20261216_085018). Gate NO_GO_SCALE: plastic beats GRU and its disabled ablation by ~12-13 pp, but loses to the classical switch-aware learner on all seeds (ID -2.29 pp, OOD -2.41 pp) and on return/reuse metrics. The short-budget GRU is at chance; the classical control uses a public timing prior. No evidence of superior total compute efficiency. GPU-native diagnostic runs in under about a minute (exact wall time missing). Preserve v0.6 as a mechanistic positive control, not a path to scaling. Next action: archive full report and exact script; design a new bounded test of transferable knowledge across genuinely different tasks/lifetimes only after research and strong classical baselines, rather than spending more compute on this failed gate. See EXPERIMENTS.md. No new experiment initiated.

## v0.6 archive complete
Exact script and full user-supplied report are now committed: `experiments/fuckit_v06_adapt.py` and `experiments/results/v06_20261216_085018_report.json`. Full run 54.9668493 s, 18,707 parameters, torch 2.12.1+cu126, CUDA 12.6. Source SHA256 8b96ce4e8f1efb0fd5b26983cba174c98619eefd5439239de5bb3d52bc3ced3c; uploaded report SHA256 5dcb5a1e8cb518be0e4926333d70ed3ff5c73ca0450d3c378a46104e67fe44f7 (CRLF). NO_GO_SCALE unchanged. Next: research a new, nontrivial transfer-across-lifetimes diagnostic with budget-matched strong baselines before implementation. No additional user artifact required; model checkpoints remain local.

## v0.7 prepared (not run)
See `experiments/FUCKIT_V07_SPEC.md` and `experiments/fuckit_v07_transfer.py`. GPU-native logged contextual-bandit transfer across changing goals; mixed success/failure versus same rows censored, success-only, scratch, unrelated and strong kernel regression controls. CPU smoke passed; exploratory classical CPU comparison shows negative transfer possible. No CUDA run or neural training yet. Next single action: user runs `python fuckit_v07_transfer.py`, returns `report.json`. No claims of cumulative culture or efficiency.

## v0.7 completed (latest)
Gate NO_GO_SCALE. GPU smoke passed, 51 fits, all seeds. Detailed prior failure outcomes improve MLP expected success versus censoring identical rows by +1.99 ID/+1.29 OOD percentage points, 3/3 signs in both. Mixed slightly exceeds best tested KRR average (+.33 pp) but misses preregistered 1 pp and all-seed gate; fit/eval ~32x slower based on rounded console timings. Evidence supports information value in this synthetic diagnostic, not a neural/cultural compute breakthrough. Next single action: obtain full `fuckit_v07_runs/20261216_085842/report.json` to archive and inspect family-level results, actual wall time and costs. Then research and test matched classical mixed/censored ablation before designing a new experiment; no scaling unchanged.

## v0.7 full report archived
`experiments/results/v07_20261216_085842_report.json` (uploaded SHA256 0878798207c2567f36c66fa7c0f095049ba6bbf9b0008dab24fc75240da5e7da), full run 6.2538348 s. Across 96 paired families, mixed beats censored 60/96 ID and 60/96 OOD, success 58/96 and 53/96, scratch 59/96 and 55/96, best tested KRR mixed RBF1 54/96 and 53/96. Exact mixed fit+eval 0.6790564 s total, KRR 0.0199218 s (~34.1x), shared source/own generation and selection 0.0240 s not allocated; no equal-quality cost result. Gate NO_GO_SCALE unchanged. Next: matched classical censored-vs-full outcomes audit using fresh preregistered seeds, before any new architecture. All required v0.7 evidence archived.

## v0.7b prepared, CUDA pending
New classical matched partial-label ablation: `experiments/FUCKIT_V07B_SPEC.md` and `experiments/fuckit_v07b_classical.py`. Five fresh seeds, 160 worlds, 30 fits, same generator as v0.7. Kernel logistic with observed-event marginal likelihood is primary; ridge with uniform imputation secondary. CPU smoke and Cholesky parity passed; GPU untested. Next action: run `python fuckit_v07b_classical.py` beside v0.7 and supply full JSON. Do not treat this as new intelligence architecture.

## v0.7b completed (latest)
CUDA smoke PASS; all 30 fits completed, fresh seeds 711–715, 160 worlds. CLASSICAL_INFORMATION_BENEFIT. Mixed minus censored mean expected success: kernel logistic +2.1031 pp ID/+1.5559 pp OOD; ridge +2.3534/+1.1740 pp. All five seed differences positive in both splits for both algorithms. Confirms detailed failure outcome information benefits classical learners in this synthetic domain; neural networks unnecessary for this effect. Mixed ridge fit+eval roughly 6–10 ms per 32-world batch (rounded console timings). No claim about general intelligence, actual culture, or equal-quality compute comparison. Full report pending: `fuckit_v07b_runs/20261216_090833/report.json`. Next archive full report and investigate cumulative, selective transfer over multiple successive lifetimes with equal acquisition/communication budget, after research. No new experiment initiated.
