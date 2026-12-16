# Experiment ledger (2026-12-16)

Historical summaries below are reconstructed from the conversation and uploaded logs, not independently rerun. Scores are as printed. Scripts are preserved under experiments/; run them from that directory in native Windows CMD with required dependencies. Older numerical results are conversation-derived; raw JSON/checkpoints remain on user's PC. Distinguish reported results from hypotheses.

## State-transfer probe
Script: state_transfer_probe.py. Synthetic common similarity transform across 1024 operators, 3 seeds. Favorable transfer needed 32 vs 16384 target queries (512x); repaired cases 1054/1182 queries (13.9-15.5x). Including source observations only ~1.86-2x. Measured time ~0.13 vs 0.0003 s; diagnostic missed crafted blind spot 0/3. NO-GO: benchmark assumes common structure; sample efficiency is not compute efficiency.

## v0.1 and v0.2
- fuckit_v01.py: evolved feature mask and 3 plastic parameters, population 128, 40 generations, 3 seeds, 5.5 s. Held-out cost ID/OOD evolved 68.61/64.67%, classical selected-feature SGD 72.19/65.81% (historical reported metrics; direction/definition must be verified against code). NO-GO; simple feature selection and fixed learning rule, not emergent intelligence.
- fuckit_v02.py: mutable four-instruction learning program, online regression, 3 seeds, 27.3 s. Mean OOD 0.6744 vs random .6883, SGD .7123, NLMS .7114, ~13x slower inference; search ~3.5 s vs classical .03-.136 s. Rediscovered variants of NLMS; no compelling compute advantage.

## v0.3 ecosystem and audit
fuckit_v03.py initially crashed due to shadowing init; use fuckit_v03_fixed.py. Four arms private/shared resource x board/no-board, 64 organisms each, 48 steps/life, 80 generations, 3 seeds, 33.6 s. Original solo energies per seed [private_no_board, shared_no_board, private_board, shared_board] = [26.448,12.194,25.395,12.037]; [25.608,10.687,14.291,12.405]; [24.330,12.100,26.269,12.391]. Heuristic 30.746,31.726,32.503. Solo gate NO_GO_OR_INCOMPLETE 3/3. Board message averages lost individual context; plasticity delta negative in 9/12. Simulated cost not hardware FLOPs.
Audit: python fuckit_v03_audit.py, 67.6 s, 3 seeds, matched evaluation all four environments and mixed lineages pairwise duels, board on/off, reversed placements. Shared/no-board beat private/no-board in all 6 direct contests. Solo inferiority partly specialization, not proof competition worsens intelligence. Matched means in same order: private/no board [24.37,11.69,21.29,12.23]; competition/no board [31.13,29.78,28.57,28.39]; competition+board [17.21,27.51,31.42,28.77]. No reliable cultural benefit. No teacher/developmental genome.

## v0.4 engineering qualification
FUCKIT_V04_SPEC.md, fuckit_v04_core.py (30/30 PASS, 0.291 s), fuckit_v04_loop.py (16/16 PASS, 0.197 s). RTX 3090. DNA changes developed topology and operation; recurrent memory; newborn state reset; bounded compositional tools; individual failure records with context/provenance; public artifacts persist; exact checkpoint replay and RNG. Handwritten positive controls. No autonomous evolution, learning efficacy, teacher or structural growth. First toy y=(x+3)k mod 256 trivially invertible; not a scientific benchmark.

## v0.4 cultural artifact gate
python fuckit_v04_experiment.py, 3 seeds, 12 dev + 8 held-out tasks/seed, 1024 candidates/task, 24576 test candidates/arm, 26.89 s. No dev task fully solved by any arm; no cultural bootstrap. Held-out:
| Arm | Solved/24 | Accuracy | Test s | Reused winners | Failure ancestry |
|---|---:|---:|---:|---:|---:|
| private | 1 | .1229 | 1.163 | 0 | 0 |
| success | 3 | .1780 | 1.392 | 4 | 0 |
| success_failure | 0 | .0903 | 1.534 | 16 | 16 |
| selective | 1 | .1141 | 1.310 | 0 | 0 |
| fixed_social | 1 | .1205 | 1.514 | 17 | 17 |
| restart | 2 | .1427 | 1.152 | 0 | 0 |
| immortal | 1 | .1377 | 1.187 | 15 | 0 |
| beam | 0 | .0354 | .602 | 0 | 0 |
No evidence of useful culture; reusing failed programs is not causal failure learning. Report folder 20261216_075625_experiment. No teacher/ecological duels/lifetime structural growth.

## v0.4 teacher bootstrap
python fuckit_v04_teacher_gate.py, frozen deterministic demonstrations, not LLM; no test-time teacher, 35 disjoint test tasks, 28.89 s.
| Arm | Solved/35 | Accuracy | Test s |
|---|---:|---:|---:|
| private | 5 | .2045 | 1.691 |
| demo_success | 6 | .2521 | 2.202 |
| demo_success_failure | 6 | .2405 | 2.146 |
| demo_fixed | 7 | .2461 | 2.151 |
| beam_private | 3 | .1804 | 3.197 |
| beam_demo | 5 | .1854 | 2.119 |
| enumerate_demo | 12 | .3656 | .101 |
Enumeration solved 11/11 one-step, 1/12 two-step, 0/12 unlinked. Success+failure two-step 3/12 vs success 1/12, unlinked both 0/12. Small heterogeneous samples, not proof of failure learning. Classical enumerator wins overall at ~22x lower test wall time than demo_success. Report folder 20261216_075904_teacher_gate.

## v0.4 exact baseline - domain closed
python fuckit_v04_exact_baseline.py; reversible permutation DSL, meet-in-the-middle. Prefix maps 194, suffix 2178, shared setup .1521 s. No hidden-label selection. 35/35 candidate coverage; unique 31/35. Exact_private 33/35 solved, .9995 acc, .1522 s test; exact_demo 35/35, 1.000, .2508 s test. Whole run .734 s. Report folder 20261216_080231_exact_baseline. NO-GO for domain: strong baseline trivially dominates; no further permutation training.

## v0.5 Crafter pilot
Native Windows CMD: `set "PYTHONUTF8=1" && python -m pip install crafter==1.8.3 && python fuckit_v05_crafter.py`. CP1252 decode issue fixed by PYTHONUTF8=1. CPU sim, CUDA training/inference. 121011 trainable params reported. 24 rounds x256 =6144 interactions/arm; one seed; 8 frozen held-out worlds; scores random 1.101, recurrent 1.013, plastic 1.969, plastic_disabled 1.221. Mean achievements 1.750/2.250/2.750/2.125. Test times 4.75/7.29/7.38/7.63 s. Not leaderboard protocol, no evolution or culture. Report folder 20261216_080920_crafter.

## v0.5 frozen validation
`python -m pip install psutil && python fuckit_v05_validate.py`; 32 fresh worlds/arm, batch8, life512, frozen. Scores 1.5047/1.5163/1.8450/1.6231; mean achievements 2.406/2.469/2.781/2.625; elapsed 72 s, ~293 interactions/s. Plastic vs random +.34036 CI [-.09858,.69450]; vs recurrent +.32870 [-.04888,.53928]; vs disabled +.22197 [-.11818,.41289]; all conditional world bootstrap intervals cross zero; same training seed. Report validate_20261216_081127.

## v0.5 independent replication
python fuckit_v05_replicate.py; seeds 1,2,3; 6144 train interactions/arm/seed; 16 fresh worlds/arm/seed; elapsed 4m18s. Scores in random/recurrent/plastic/disabled order:
- 1: 1.5439/1.4091/1.3570/1.6241
- 2: 1.4507/1.4282/1.8100/1.4045
- 3: 1.1896/1.2097/1.2211/1.0860
Plastic vs random/recurrent/disabled mean paired deltas +.06796/+.11371/+.09121, 2/3 wins each. Inconclusive. CPU process ~100% one logical core, total CPU ~10-25%, GPU often 10-40%, torch 20-22 MiB. Report folder 20261216_081545_replicate.

## v0.5 throughput qualification
python fuckit_v05_speed_probe.py; 16 worlds x96 ticks, workers 0,2,4,8,16: 514.55,775.56,1122.78,1203.88,1420.16 steps/s, max 2.76x, all parallel traces failed parity. Do not use this transport as-is.
python fuckit_v05_speed_fixed.py; runtime-only stable creature ordering, duplicate serial reproducible; 32 worlds x160 ticks. All traces equal. Workers 0/0/2/4/8/12/16: 481.51/473.48/784.82/1209.12/1287.34/1562.46/1546.79 steps/s; best 12 workers 3.245x, 6.30 s including startup vs 17.54 s first serial. At 12 workers policy .4218 s, env+IPC 2.2916 s of 3.2769 s rollout; CPU ~42%, GPU ~27%. Report folder 20261216_082401_speed_fixed. Parity in this qualification is not proof of parity for every possible seed.

## v0.5 parallel training (latest)
python fuckit_v05_parallel_train.py; 12 persistent workers, 32 envs, seeds 4,5,6, 32768 train steps/arm/seed (196608 across two trained arms), 32 rounds, four eval arms x32 worlds x3 =384. 4m50s, 858.25 training steps/s (reported). Scores:
| Seed | Random | Recurrent | Plastic | Disabled |
|---|---:|---:|---:|---:|
|4|1.5146|1.6416|1.7518|1.2490|
|5|1.4022|1.4966|1.8606|1.6390|
|6|1.1790|1.6844|1.4904|1.6639|
Plastic paired differences vs random [.23718,.45841,.31131], mean .33563, 3/3; vs recurrent [.11022,.36402,-.19402], mean .09340, 2/3; vs disabled [.50278,.22161,-.17359], mean .18360, 2/3. No decisive plasticity evidence. Changed batch and environment ordering vs previous experiment. Report folder 20261216_082741_parallel_train. Latest bottleneck env+IPC+transfer; often ~0.6-1.2 s/round, hardware underutilized. No larger run until next informative test and optimization are planned.

## v0.6 adaptation diagnostic (prepared only)
See `experiments/FUCKIT_V06_SPEC.md` for preregistered design, controls, exact script hash, gate and CPU qualification. CPU syntax/smoke PASS; strongest classical validation for three independent RNG seeds 0.6531/0.6533/0.6538. No neural training run, no CUDA measurement. Script delivered in chat, not yet committed. Next run: `python fuckit_v06_adapt.py` (native Windows CUDA, soft 900s budget).

## v0.6 adaptation diagnostic - completed CUDA pilot
`python fuckit_v06_adapt.py`, RTX 3090, SMOKE PASS cuda; seeds 601/602/603, 80 updates x256 lives x64 steps per neural arm/seed, 7,864,320 neural training interactions total; 512 held-out lives/case. Last progress at 51.6 s (455/480), run completed, exact wall time not in console. Recurrent training times 6.16/6.20/6.11 s, plastic 10.24/10.23/10.14 s; latest throughput ~145k training interactions/s. ID means classical 65.13%, plastic 62.83%, recurrent 50.20%, plastic disabled 49.70%. Plastic paired accuracy differences (percentage points) vs recurrent +12.63 ID/+12.12 OOD, vs disabled +13.13/+12.17, vs classical -2.29/-2.41; 3/3 signs consistent for each. Classical switch mixture also beats plastic on first 8 B observations and return/reuse contrast, both ID and OOD. Gate NO_GO_SCALE. Plastic state is causally necessary for this trained controller, not proof of superior learning; short-budget GRU stays at chance, and the classical control has an explicit A/B/A timing prior. No compute advantage established. Report path `fuckit_v06_runs/20261216_085018/report.json`; full report and model checkpoints not supplied, numerical evidence from user console. Source SHA256 matches preregistered spec in chat runtime. No further training requested or started.

### v0.6 full JSON audit
Archived `experiments/results/v06_20261216_085018_report.json` and source `experiments/fuckit_v06_adapt.py`. Exact wall 54.9668493 s; 18,707 parameters. Mean ID/OOD/ID_novel/OOD_novel accuracy (%): classical 65.1255/64.4257/61.1257/61.8256; plastic 62.8337/62.0127/60.3078/60.9039; recurrent 50.2004/49.8922/50.0275/50.0102; disabled 49.6999/49.8464/49.9868/49.9420. Classical selection 0.9035 s plus four test cases x3 0.6370 s; plastic training 30.5989 s plus evaluation 0.4273 s; recurrent training 18.4639 s plus evaluation 0.2908 s. Plastic measured arm stages ~20.1x classical, lower accuracy; not equal-quality or full-cost Pareto comparison (shared initialization and data generation not separately allocated). No conclusion on more general tasks. Report status complete, decision NO_GO_SCALE. Checkpoints not archived.

## v0.7 transfer diagnostic (prepared only)
Preregistered in `experiments/FUCKIT_V07_SPEC.md`, source `experiments/fuckit_v07_transfer.py`. CPU syntax/logic/17 paths qualified; full-dimension exploratory classical RBF baseline mixed history underperformed scratch on all three CPU seeds. No CUDA or neural optimization performed. Gate REPLICATE_ONLY only if mixed neural beats all controls on all seeds and >=.01 mean expected success gain in both splits. Next `python fuckit_v07_transfer.py`.

## v0.7 transfer diagnostic - CUDA completed
User console 20261216_085842; SMOKE PASS cuda; 51/51 fits completed, seeds 701/702/703, 32 families each. Full JSON not yet supplied. Mean ID/OOD expected success (%; rounded from console): MLP scratch 36.53/35.03, success 37.19/35.59, mixed 38.62/36.38, censored 36.62/35.10, unrelated 31.55/31.16, strongest tested KRR mixed RBF reg 1 38.28/36.05. Exact paired deltas mixed vs censored +1.994/+1.285 pp, vs scratch +2.090/+1.351 pp, vs success +1.422/+0.792 pp, vs KRR mixed RBF1 +0.334/+0.328 pp. Mixed vs censored wins all 3 seeds both splits with matched rows, evidence that detailed outcome labels for prior failures help this particular learner on changed goals. No evidence of cumulative culture, causal discovery or compute advantage. Mixed vs success misses OOD threshold; KRR mixed RBF1 misses both thresholds and beats mixed on seed 701 ID; KRR scratch RBF1 also misses OOD threshold by a tiny margin. Gate NO_GO_SCALE. Mixed mean fit+eval .226 s vs KRR mixed RBF1 .007 s (~32x, rounded timings; excludes common log generation and other costs; not equal-quality curve). Warm-up confounds first scratch fit 2.009s. Exact wall time absent from console, last progress 5.1s. Full report path `fuckit_v07_runs/20261216_085842/report.json`. Preserve full report and investigate classical matched mixed/censored ablation before new claims or scaling. No new training initiated.

### v0.7 full report audit
Full JSON archived at `experiments/results/v07_20261216_085842_report.json`; wall 6.2538348 s. Exact mean expected success ID/OOD (%): mixed 38.6166/36.3811; censored 36.6226/35.0958; success 37.1945/35.5891; scratch 36.5267/35.0301; unrelated 31.5458/31.1584; KRR mixed RBF1 38.2825/36.0529; KRR scratch RBF1 36.8481/35.3823. Family-level mixed wins across 96 paired worlds ID/OOD: censored 60/60, success 58/53, scratch 59/55, unrelated 86/83, mixed RBF1 54/53; zero ties. All 3 seed means mixed>censored; descriptive family counts, not independent replications of shared seed effects. Mixed fit+eval 0.6790564 s; KRR mixed RBF1 0.0199218 s (~34.1x); same source and own interactions 32768+2048 per seed, 3072 transmitted per seed. Shared generation and selection .0239989 s total, not allocated; first scratch fit warm-up confound. Gate NO_GO_SCALE. Next isolate whether detailed failure outcomes also benefit classical learners; prior architecture has no demonstrated efficiency advantage.

## v0.7b classical matched outcome diagnostic (prepared only)
See `experiments/FUCKIT_V07B_SPEC.md` for source hash, research, fresh seed protocol, 30 fits and gate. Syntax and CPU smoke passed; batched LU CPU MKL issue avoided with parity-checked Cholesky. No CUDA results yet. Run `python fuckit_v07b_classical.py` beside v0.7.

## v0.7b classical matched outcome diagnostic - CUDA completed
User console 20261216_090833, RTX 3090, SMOKE PASS cuda, 30 fits on seeds 711–715, 32 worlds each. Primary kernel logistic gate PASS both splits: mixed-censored ID deltas (pp) [2.0338,3.1722,2.3683,1.5568,1.3844], mean 2.1031; OOD [1.4915,1.5623,1.9449,1.4626,1.3180], mean 1.5559. Secondary ridge gate PASS both splits: ID [2.4400,3.3516,2.7328,1.5220,1.7206], mean 2.3534; OOD [0.8300,1.1940,1.6265,0.9995,1.2202], mean 1.1740. Decision CLASSICAL_INFORMATION_BENEFIT. Supports information value independent of neural architecture; same mixed/censored rows and own observations. Ridge uniform imputation deliberately weaker than observed-event likelihood. Does not establish autonomous cultural transmission, superiority across seed sets, or equal-quality efficiency. Rounded console timing mixed ridge fit+eval 6.0/5.9/5.9/5.9/9.5 ms per 32 worlds, kernel logistic 280.1/309.6/292.6/270.8/274.8 ms. Exact wall time and per-world metrics pending full JSON `fuckit_v07b_runs/20261216_090833/report.json`.

### v0.7b pasted full-report checkpoint
Complete JSON supplied directly in user message, exact wall 7.1238525999942794 s, warmup 0.06782659998862073 s, torch 2.12.1+cu126, CUDA 12.6, RTX 3090. Gate matches console exactly. Raw JSON not archived from direct message (no accessible attachment); local report path recorded above. Owner clarified that further ordinary classifier iteration is off-goal: pursue genuinely new architecture, not neural networks by default. See CURRENT_STATE.md architectural reset.

## v0.8 executable knowledge candidate (prepared only)
See `experiments/FUCKIT_V08_SPEC.md`; source committed `experiments/fuckit_v08_brain.py`. Public ARC-AGI-2 training split, hash-fixed 160 source +160 held-out, three arms, exact pass@1, actual all-in time. No neural or external model. py_compile, smoke, and full 2-worker technical mock pipeline PASS (500 duplicate easy synthetic fixtures, all arms 160/160, NO_BREAKTHROUGH). NOT scientific results. No real data due container DNS. Preregistered >=20% solved and >=10x all-in wall at equal solved counts vs both internal baselines, otherwise NO_BREAKTHROUGH. Run `python fuckit_v08_brain.py`.

## v0.8 real ARC pilot - completed
User console 20261216_091741. SMOKE PASS. Real ARC-AGI-2 public training data, 160 held-out tasks per arm. Solved at 32/128/512/2048 expansions: static 4/5/5/5; global 4/4/5/5; brain 4/4/5/5. All-in worker seconds at 2048: 41.1415391/101.2517848/99.9922262; shared source discovery 48.1301901 worker seconds charged to learned arms. Reported equal-quality parallel wall ratios static/brain .4253543363, global/brain 1.008435693. Gate NO_BREAKTHROUGH. CPU ~84–88% at sampled stages. Exact end-to-end wall and task-level behavior not available in console; report and brain.json pending. No claim that tasks solved are identical or that symbolic learning generally fails. Limited DSL and search bottlenecks not yet disentangled.

## v0.8 full report and brain audit (closed)
Both raw JSON artifacts archived and read-back verified: `experiments/results/v08_20261216_091741_report.json` (uploaded SHA256 6edeb09c45fdd9138ec90ee0ba3c01d311731d5a5e19c2eada6692a7e9722dc4) and `experiments/results/v08_20261216_091741_brain.json` (d5fde74a3b5043b91402223310ce3555b7d56485f714df1126c6d4d0ebdd63b1). Dataset SHA256 270f2ef8adafa0d0df099a9335d6ff27f25838de75af3ce778e4c872228b9958; 160+160 IDs disjoint. Total wall 18.8690778 s. Source 8/160 demonstration-consistent programs, 160355 attempts, 688932 primitive-grid calls, 2 macros (`dedup,crop`, `smallest,dedup`), 62 contextual signatures. Every arm solved identical 5 heldout IDs (60c09cac,3906de3d,d511f180,28bf18c6,68b67ca3); one additional demo-consistent program per arm failed the unseen test (3194b014); 154/160 no demo-consistent program returned. Total test attempts static/global/brain 162567/172823/172803, primitive-grid calls 702793/791051/790998. Brain and global attempt counts identical on 155/160; brain lower on 2 and higher on 3. 153/160 reached exactly 1056 static or 1122 learned-arm attempts, the 3-layer beam16 structural cap (32 or 34 operations times 1+16+16), not nominal 2048 limit. This makes prioritization alone ineffective for most tasks. Source+brain calls 1479930 (2.106x static). All-in parallel wall static/global/brain 4.40807/10.45072/10.36330 s. The successful macro-like program dedup,crop,tilex2 has a shorter static solution crop,tilex2. Fixed unary DSL and limited beam cannot distinguish expressivity from pruning; absence of returned program is not proof of unrepresentability. Source inspection confirms fixed primitives/beam, not autonomous invention of new primitive learning mechanisms. Reject v0.8 unchanged; no further training or search run initiated. Next candidate must be genuinely different and researched before implementation; avoid treating ARC-specific DSL engineering as the project goal. If root-cause separation is necessary, inspect the existing dataset archive and run a bounded complete depth-three search on a preregistered subset solely as diagnostic, not as architectural progress.

## 2026-12-16: installation preflight passed and smoke wrapper prepared
User console confirms PSRN 0.1.3 installed/imported in system-site-packages venv; inherited torch 2.12.1+cu126, CUDA 12.6, RTX 3090. Python 3.10 install path; symengine 0.11.0, deap 1.3.3, numpy 1.26.4, scipy 1.15.3, sympy 1.14.0, numba 0.65.0. pip warned invalid inherited distributions -ympy/-orch; no repair attempted or needed for import. First command failed because CMD concatenated lines; use one line with &&. No personal filesystem paths archived.
`experiments/fuckit_pse_smoke.py`, commit 3a05569e38bd325116e0598db1df761d9b928cd5, exact source read-back verified. Direct official PSRN_Regressor API (not a custom enumerator), package's 20-point sinh fixture, 2 inputs, 3 layers, Add/Mul/Sub/Identity/Exp/Neg, const fit enabled, GP default, seed 901, 150s soft fit budget per run. Separate child processes, fresh mask dir then reuse, matching hashes required. No target probe; choose valid expression by independently evaluated training MSE, check 19 midpoint ID and 64 extrapolation OOD samples. Gate both train/ID MSE <=1e-6 and OOD <=1e-4; fixed exp(+/-x) and intercept least squares as known-basis diagnostic only, not blind discovery. Record mask init, fit, worker/parent wall, package versions, hashes, PyTorch allocation/reservation, sampled whole-device usage, CPU/RAM/GPU status every ~5s, remaining time budget. Parent terminates child at nominal 600s shared deadline or sampled whole-GPU >=22000 MiB; PyTorch allocator fraction also capped at 22000 MiB. Polling, nvidia-smi latency, external/non-PyTorch memory and termination overhead mean this is not an absolute instantaneous VRAM or exact wall guarantee. No predicted completion ETA until measured, prints remaining budget. Source reviewed against upstream main API; installed wheel execution and syntax not independently tested here; no local CUDA access. Fixture is deliberately easy and only technical qualification; not paper reproduction or intelligence result. If not qualified, preserve report/logs and diagnose, no expansion by default.
Next command (native CMD from Downloads): curl.exe -fL "https://raw.githubusercontent.com/Mantiee/fuckit/3a05569e38bd325116e0598db1df761d9b928cd5/experiments/fuckit_pse_smoke.py" -o fuckit_pse_smoke.py && pse_venv\Scripts\python.exe fuckit_pse_smoke.py
Return console and report.json, which contains no absolute filesystem paths by design except console/report path printing. Worker logs may contain local paths; sanitize before archiving.
