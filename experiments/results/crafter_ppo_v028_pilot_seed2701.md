# Crafter PPO ResNet staged pilot - seed 2701

Date: 2026-12-17
Evidence: owner-provided PowerShell output and parsed local report.
Run directory: `crafter_ppo_runs/baseline_v028_pilot_15m_retry`
Status: `PARTIAL_BUDGET`; this is a successful partial training run, not a failed run.

## Training and evaluation curve

| Actual training steps | Completed training episodes | Training score | Frozen evaluation score (64 worlds) | Training wood-pickaxe rate |
|---:|---:|---:|---:|---:|
| 32,768 | 188 | 1.92078 | 2.06882 | 0.00% |
| 102,400 | 572 | 2.98463 | 5.17751 | 1.92308% |
| 253,952 | 1,391 | 5.99312 | 8.44733 | 21.78289% |

At report end:
- Seed 2701: 311,296 actual training interactions, 76 PPO updates.
- Frozen evaluation interactions: 34,233.
- Elapsed cumulative runner budget: 909.51 s.
- Three milestone evaluations completed: 32,768 / 102,400 / 253,952 actual steps.
- Checkpoint `seed2701.pt` exists (49,202,507 bytes).
- Seeds 2702 and 2703 have not started.
- Last update throughput ranges 355.17-385.05 steps/s across the last five updates.

## Aggregate update profile

76 updates, 861.375 s aggregate update wall, 361.394 steps/s; median update 11.252 s, p95 12.562 s.

| Stage | Wall | Fraction |
|---|---:|---:|
| Environment + IPC | 304.746 s | 35.38% |
| PPO optimization | 256.239 s | 29.75% |
| Policy inference | 193.020 s | 22.41% |
| Storage | 66.068 s | 7.67% |
| H2D | 21.283 s | 2.47% |
| Bootstrap + GAE | 10.773 s | 1.25% |
| Preprocess | 4.957 s | 0.58% |
| D2H | 3.305 s | 0.38% |
| Other | 0.986 s | 0.11% |

Peak allocated VRAM 4,291.55 MiB; peak reserved 6,864 MiB. The profile's worker maximum sum is 273.19 s and environment remainder proxy 31.56 s; do not treat worker CPU-time sum as wall critical path.

## Interpretation

Positive learning signal on this seed: training score increased 1.92 -> 5.99; frozen evaluation score increased 2.07 -> 8.45; wood-pickaxe training achievement increased 0 -> 21.78%. The 250k checkpoint exceeds the preregistered per-seed wood-pickaxe minimum of 20%, but this is an intermediate checkpoint, not the final 1M gate. Frozen score is measured on 64 held-out worlds; it is not directly interchangeable with the training score or the historical public training curve.

This does not qualify the baseline: only one seed is present, only 254k milestone evaluation is available, and no final 1M results exist. No candidate Fuckit mechanism has been trained or compared.

## Next step

Continue the **same seed 2701 run and same output directory** to the 1M-step milestone, preserving its checkpoint and report. Do not restart, change hyperparameters, or start seeds 2702/2703 yet. Increase the runner's cumulative `--max-seconds` to 3600 (not 3600 additional seconds). Inspect 500k and 1M training/frozen metrics and sustained profile before deciding whether to pay for the other two seeds. This is a staged baseline qualification, not an architecture experiment.

No speed optimization or new architecture is proposed.
