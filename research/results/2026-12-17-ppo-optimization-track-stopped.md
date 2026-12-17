# PPO optimization track stopped

Date: 2026-12-17
Branch: `v027-ppo-optimization`

## Decision

Stop work on the v0.27 PPO performance-optimization track. Do not run the proposed 8-update deterministic Baseline-vs-Fast test, further throughput benchmarks, CUDA Graph work, overlap experiments, or three-seed training for this optimization.

Reason: the measured benefit is too small and too noisy to justify additional engineering and validation time. The one-update deterministic correctness result remains archived as a valid narrow result, but it does not justify continuing the optimization effort.

## Final evidence retained

- Deterministic one-update Fast A/B parity passed exactly: model, optimizer, RNG, episode count, eight worker snapshots and trajectory hash matched.
- Deterministic one-update Baseline A vs Fast A parity also passed exactly.
- Throughput did not establish a repeatable gain:
  - Baseline A: 322.84 update-only / 180.44 all-in steps/s.
  - Fast A: 326.44 / 172.18.
  - Fast B: 348.86 / 184.37.
  - Baseline A -> Fast A: +1.11% update-only, -4.58% all-in.
  - Fast A/B update-only variation: +6.87%.
- CUDA Graph remains rejected/unqualified.

## Operational consequence

Keep the existing baseline as the reference implementation. Do not spend further project time trying to make Fast, Graph or overlap production-ready. Preserve all artifacts and reports; no destructive cleanup.

Return engineering and experiment time to the core Fuckit research objective: measurable learning, discovery of useful abstractions/competencies, transfer and generalization across environments. Any future systems optimization must first show a plausible material end-to-end benefit with a cheap, controlled measurement before receiving more engineering time.

This is a prioritization decision, not a claim that Fast is incorrect. No full-training approval is granted by the one-update parity result.
