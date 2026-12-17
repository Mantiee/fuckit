# Crafter PPO ResNet - seed 2701 final evaluation

Date: 2026-12-17
Run: `crafter_ppo_runs/baseline_v028_pilot_15m_retry`
Evidence: user-provided PowerShell extraction from the local report.

## Completion

- Seed 2701: 1,003,520 physical training steps; complete=true.
- 245 PPO updates.
- Seed 2702: 154,744 steps, incomplete when user stopped the run.
- Seed 2703: not started.
- Overall report status is ERROR_OR_INTERRUPT because the multi-seed run was manually interrupted; this does not invalidate seed 2701's complete=true result.

## Frozen evaluation (64 episodes/worlds per checkpoint)

| Training steps | Frozen score |
|---:|---:|
| 32,768 | 2.0688 |
| 100,000 | 5.1775 |
| 250,000 | 8.4473 |
| 500,000 | 12.9735 |
| 1,000,000 | 21.4868 |

Final achievement success rates:
- collect_wood 100.00%, collect_stone 76.56%, collect_coal 50.00%.
- make_wood_pickaxe 95.31%, make_wood_sword 85.94%.
- place_table 98.44%, place_furnace 37.50%, place_stone 75.00%, place_plant 87.50%.
- defeat_zombie 84.38%, defeat_skeleton 23.44%, eat_cow 79.69%.
- make_stone_sword 28.13%, make_stone_pickaxe 3.13%.
- collect_iron 0%, collect_diamond 0%, make_iron_pickaxe 0%, make_iron_sword 0%, eat_plant 0%.

Random evaluation score from the same run report: 1.3878. Final frozen score is about 15.5x this random score. This is a within-run comparison, not a comparison to an external benchmark.

## Interpretation

The score rises monotonically over the five saved evaluation checkpoints, from 2.07 to 21.49. The agent reliably learns basic gathering, workbench, wood tools and some stone/coal progression. The bottleneck is clear: transition into the iron/diamond technology chain. Iron collection and iron tools remain at zero; stone tools are also weak. The result is one completed seed on 64 frozen evaluation episodes, not a three-seed baseline qualification and not evidence of peer-learning transfer.

## Project decision

Do not restart or continue the interrupted baseline merely to complete the remaining seeds without first reviewing the experiment's value. Preserve seed2701 as the completed reference run and seed2702's partial checkpoint/report as an interrupted artifact. Next research should target the observed progression bottleneck and test whether peer experience, especially informative failures, transfers reusable causal/temporal knowledge beyond own-experience replay and strong social-learning controls. Use the existing seed2701 checkpoint/evaluation as a reference, but keep candidate comparisons matched and do not claim a new mechanism from this baseline alone.
