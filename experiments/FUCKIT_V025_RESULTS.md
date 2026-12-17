# v0.25 - completed intervention-induced concepts pilot

**MECHANISTIC_PASS; NO_GO_SCALE.** The candidate is classical online signed spherical clustering with a retained dictionary, not a new intelligence mechanism.

32 independent chains × 8 generations × 8 source differences = 2048. 4 × 96 × 32 = 12288 independent held-out test differences shared by all generations/arms. 737280 prediction evaluations, excluding two trivial self-test fixtures. Main seeds 25001–25032, test seeds +100000, bootstrap seed 25099. No test feedback. Actual JS tool execution wall 5819 ms, source generation 19 ms, test generation 100 ms; time includes self-test, fitting, scoring, bootstrap, not code writing, tool overhead, network, archival or serialization. Coarse Date.now times, no hardware utilization or independent native rerun. No GPU or owner PC. 

## Results
Per-chain normalized MSE then macro-average, lower better. Large / small noisy / remixed sensors / compound interventions, G8:
| Arm | Large | Small | Remixed | Compound |
|---|---:|---:|---:|---:|
| culture | .007519 | .076929 | .777651 | .323411 |
| replay | .007519 | .076929 | .777651 | .323411 |
| scratch | .431366 | .479295 | .853235 | .517003 |
| last | .152933 | .214322 | .795326 | .371420 |
| nn | .027700 | .149963 | .671506 | .255265 |
| pca | .009992 | .218178 | .608248 | .014922 |
| raw | .018456 | .562926 | .018551 | .031039 |
| oracle | .001562 | .047335 | n/a | n/a |

G1 culture large/small .425594/.485042; G8 .007519/.076929. Macro recall by generation .5296875,.89375,.971875,.9947917,.9947917,1,1,1; final precision .9947917. These are thresholded absolute cosine best-match scores, not one-to-one identification or exact recovery of latent scalar values. Combined stable-family paired NMSE improvement vs scratch .413107 [95% chain-bootstrap .352284,.471661]; vs last .141404 [.095784,.185967]; vs nn .046608 [.044792,.048511]; vs pca .071861 [.062612,.080950]. All mechanistic thresholds pass. The candidate and replay have identical dictionaries and errors in all 256 pairs. G8 state 520 logical bytes vs 6144 raw archive (11.82x); total G1–G8 mean payload 3987.75 vs 27648 bytes per chain (6.93x, counting snapshots, not physical network). Replay can instead transmit exactly the same online sufficient statistics. G8 summed fit+eval culture 66ms vs replay 74ms, nn 379ms, pca 168ms; millisecond resolution and heterogeneous quality preclude meaningful equal-quality speed claim. Candidate never beats equivalent incremental classical clustering. No 10x demonstrated total compute advantage.

## Limits and failure
No named concepts, known root count or target labels passed to learner. However generator imposes linear additive mixing of independent root intervention effects, pair differences given directly; initial latent context cancels algebraically and was not separately generated (deviation/optimization relative to prose spec). Vectors rejected at absolute cosine >=.75 when generating true directions; source changes single roots by signed magnitude .8–2.4, known paired structure, fixed .82 clustering threshold, >=2 observations for retention. This is a strong inductive bias; concept geometry is recovered only under those assumptions. Best cosine matching permits duplicates. No latent DAG, nonlinear representation, changed task objective, action selection, autonomous interventional acquisition, or real environment measured. Two stable tests are shifts of strength/noise with same sensor basis, not independent environment dynamics. Remixed basis and compound experiments expose fragility (PCA handles compounds much better, raw dominates remixed large changes). Oracle absent in both stress tests. No external benchmark or SOTA CRL reproduction. No equal-quality end-to-end scaling evidence. Gate rejects architecture despite good narrow positive control.

## Reproduce / archive
[Pre-run protocol](FUCKIT_V025_SPEC.md) commit c590f8a7505b0574e0e73a76df49a4212936ee50; [source](fuckit_v025.js) commit 5989560ffa320d2005b6349a365c2301535df086; [raw per-chain per-gen scores, payload and times](results/v025_report.json) commit 9d42eed0f898d52c618a128fd6cddd42d537b801. Raw observations not stored, deterministic seed reconstruction; no independent repeat. Node.js from repo root: `node experiments/fuckit_v025.js v025_report.json`. Native Node CLI untested. 
Next: investigate discovery of compositional causal models under multi-factor interventions and sensor changes on an external benchmark; require strong classical sparse coding/ICA/CRL controls and actual action utility. Do not scale spherical clustering.