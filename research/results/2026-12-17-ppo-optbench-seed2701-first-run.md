# PPO RTX 3090 matched benchmark - first native run

Date: 2026-12-17
Source: user-provided PowerShell stdout from \`run_crafter_ppo_optbench.ps1\`.
Hardware: RTX 3090 24 GB, Windows 10, PyTorch/CUDA environment pinned by source checkpoint.
Source checkpoint: seed 2701, 1,003,520 physical steps, 245 updates.
Each completed mode performed 8 PPO updates / 32,768 environment interactions, ending at 1,036,288 physical steps.

## Results

| Metric | baseline | fast | Difference |
|---|---:|---:|---:|
| All-in steps/s | 300.12 | 346.19 | +15.35% |
| Update-only steps/s | 356.42 | 388.71 | +9.06% |
| Update p50 | 11.377 s | 10.578 s | -7.02% |
| Update p95 | 12.168 s | 10.831 s | -11.00% |
| Peak allocated VRAM | 4291.5 MiB | 4291.6 MiB | effectively equal |
| Peak reserved VRAM | 6884 MiB | 6884 MiB | equal |

Do not treat the +15.35% all-in result as a steady-state training gain. Worker startup differed substantially: 12.41 s for baseline vs 6.46 s for fast. The more relevant update-only gain is +9.06%, below the predeclared >=10% selection threshold and based on only one 8-update run.

## Correctness blockers

The baseline and fast final hashes are not equal:
- baseline model SHA-256: \`7d6707c2317a8558ad20376f60753bf7fd82763b23b0eb2f815f89a4566b31be\`
- fast model SHA-256: \`80623bc94fd38f5bf25120cdeeb4ffebb43811cd775d0dbf75a143dbb8ce6063\`
- baseline trajectory SHA-256 begins \`82d9d4f5d2b7285744ea4504ae42412f107bd1bae4...\`
- fast trajectory SHA-256 begins \`4d653844e5950297c88e6a3bc62720c068b85495ad...\`

This is a failed strict-equivalence check, not proof of a material quality regression. Exact parameter deltas and action/trajectory divergence have not yet been measured. Possible CUDA nondeterminism is only a hypothesis. Do not select fast until checkpoint tensors and rollout traces are compared and a same-mode repeat estimates run-to-run variance.

The CUDA Graph mode aborted before any PPO update with:
\`RuntimeError: CUDA graph / split-batch action parity failed; do not use this mode\`.
The supplied stdout does not include the detailed \`inference_parity\` values saved in \`optbench_v027_graph/report.json\`; retrieve them before diagnosing. The PowerShell suite correctly stopped and did not run overlap.

## Decision

- Baseline: control measurement completed.
- Fast: promising throughput candidate, NOT qualified due to hash mismatch and only one run.
- Graph: rejected by its startup parity gate; no training updates executed.
- Overlap: not tested.
- Original source checkpoint and original baseline run were not modified.

## Next diagnostic sequence

1. Read graph \`inference_parity\` values from its report.
2. Compare baseline and fast checkpoint model tensors (max/mean absolute and relative parameter differences), optimizer state, and environment snapshots/actions.
3. Run a second baseline and fast pair from the exact same source checkpoint, in alternating order, to estimate noise and test reproducibility. Use new output directories; never overwrite existing reports.
4. Only if fast is numerically/behaviorally equivalent within a justified tolerance, compare steady-state throughput over a longer matched run. Otherwise isolate the semantic difference before performance selection.
5. Repair Graph only after identifying the specific parity failure. Do not run overlap until the graph/split inference path passes the same gate.

No optimized mode is approved for the full three-seed training yet.
