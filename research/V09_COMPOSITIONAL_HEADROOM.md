# v0.9 research iteration 6: compositional continual-learning headroom (2026-12-16)

Status: RESEARCH_ONLY / REJECT_REUSE_ONLY_100X. No hardware run or candidate implementation. Follow-up to V09_PROBLEM_FIRST_SCREEN.md.

## Primary sources inspected
- Zhou et al., 18 Sep 2026, [paper HTML](https://arxiv.org/html/2609.22055v1), especially sections III, IV and frozen-encoder diagnostic.
- [Official project page](https://object814.github.io/Compositional-Continual-Learning/), Appendix A/B/C: metric definitions, numerical summary and plotted learning curves.
- [Authors' public benchmark repository](https://github.com/object814/Compositional-Continual-Learning-Benchmark), main README: evaluation protocol, step budgets, throughput, environment and compute requirements. Main is MuJoCo-Warp GPU version, not exactly the paper's CPU-physics branch. Physics/rendering differ; cannot silently combine training curves from one with measured time from the other.

## Quantitative audit
Published main-branch reference agent-step budgets, millions, with the last column representing the composition:
| Suite | Primitive steps | Composition steps | Total | Perfect removal of composition only: step-count ratio |
|---|---:|---:|---:|---:|
| Reach | 0.6 | 0.2 | 0.8 | 1.333 |
| Grasp | 0.8 | 0.6 | 1.4 | 1.750 |
| BinPnP | 2.4 | 0.8 | 3.2 | 1.333 |
| PnPBlock | 1.6 | 1.8 | 3.4 | 2.125 |
| DrawerPnP | 0.7 | 1.8 | 2.5 | 3.571 |
| PnPBoxClose | 1.4 | 1.8 | 3.2 | 2.286 |
| Total | 7.5 | 7.0 | 14.5 | 1.933 |

These are stated reference budgets, not measured minimum data requirements. Under the deliberately optimistic assumption that primitive-stage budgets are unchanged and all final-task training disappears, the entire suite workload still requires 51.724% of the reference agent steps. This is a conditional step-count bound, NOT a measured wall-time upper bound: per-step training and evaluation cost may vary, especially with growing PWM experts and repeated evaluations. A 100x reduction relative to 14.5M reference steps would allow at most 145,000 total agent steps, so even with zero composition training, primitive-stage training steps must fall by at least 7.5M/145k = 51.72x (98.067% reduction). For 1000x: 14,500 steps and 517.24x (99.807% reduction). This does not establish that these reductions are achievable or that equal quality holds.

Main README approximate sequential throughput on one NVIDIA L40S 48GB and 64GB host RAM: DreamerV3 58k agent steps/h, TD-MPC2 38k/h, PWM 24k/h. Dividing the reference workload by these approximate rates yields per seed, per model (six suites sequentially):
| Model | Reference hours | 100x target hours | 1000x target hours |
|---|---:|---:|---:|
| DreamerV3 | 250.000 | 2.500 | 0.250 |
| TD-MPC2 | 381.579 | 3.816 | 0.382 |
| PWM | 604.167 | 6.042 | 0.604 |
These are arithmetic extrapolations, not measured whole-suite durations, not RTX3090 timings, not quality-matched speedups. TD-MPC2/PWM repeat actions twice while DreamerV3 does not, so even agent steps are not equal physics steps. README describes slowing throughput as tasks/experts accumulate. Original paper curves use CPU physics and may have differing budgets by backbone. No actual local hardware run. Do not select slowest comparator to inflate gain.

## Evidence on quality and blockers
Appendix B reports average (BWT forgetting, lower better; FWT area-under-learning-curve advantage, higher better): DreamerV3 ER (15.69,33.55), PackNet (1.04,23.86); PWM scratch encoder (79.21,2.41), frozen encoder (3.85,36.18); frozen TD-MPC2 (34.97,38.11). BWT is an integral forgetting measure (not conventional final-point BWT); FWT is an area difference, not a time-to-threshold ratio. Frozen encoder pretraining uses expert demos from every benchmark task, including final compositions. Model capacity also differs. These aggregate metrics are insufficient to recover equal-quality wall time, cost breakdown or an oracle lower bound. Published figures exist; no accessible raw per-seed wall-time/trajectory dataset or decomposition of novel-vs-repeated learning work was located in the inspected sources. README describes local logs and W&B logging but does not supply raw public run exports in the inspected text. Do not infer missing data from aggregate curves. There is no verified matched non-neural structured model-learning result on these suites. Hardware requirements specify Linux with CUDA 12.4-capable NVIDIA driver; user wants native Windows and has 24GB VRAM/32GB RAM rather than authors' 48/64GB configuration. Smaller models are suggested, not qualified at equal quality. Full reference reruns violate the time budget; no installation or reproduction.

## Decision
Reject the narrow hypothesis that eliminating relearning of final compositions alone can plausibly supply 100x all-in savings at unchanged primitive learning cost. The conditional calculation is about reference interaction counts, not a general impossibility result. A breakthrough would have to substantially reduce initial acquisition/representation learning as well. No new architecture justified from this benchmark's published aggregate data.

Next research action: seek actual measured data acquisition vs computation decompositions and equal-quality sample-complexity gaps in learning new mechanisms from raw observations. Specifically audit benchmarks of symbolic/causal discovery or system identification with hidden nonlinear structure and changing observation maps, using strong sparse/system-identification and active learning comparators. Require a real published matched-quality efficiency gap or a defensible derivation plus cheap baseline qualification, no oracle latent state. Screen SINDy/weak-form identification, equation discovery, causal representation learning and amortized system identification rather than repackaging them. Reject candidate if the fastest matched baseline already closes the gap. No hardware action needed. Do not claim a breakthrough from the headroom arithmetic.
