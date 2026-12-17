# Crafter social learning and failure-transfer prior art

Date: 2026-12-17
Status: research-only checkpoint; no new environment run, no training and no new Fuckit architecture.
Branch: `v028-crafter-social-learning`

## Executive conclusion

Do not claim novelty for failure replay, social learning, negative demonstrations, hindsight relabeling, or recurrent memory. All have direct prior art. The unresolved project question is narrower:

> Can independent Fuckity autonomously extract reusable causal/temporal knowledge from other organisms' successful AND failed interaction histories, decide which evidence is relevant, and transfer it to a genuinely changed task/dynamics distribution - without a hand-authored operation catalogue - at lower total interaction + compute cost than strong replay, social-prediction and meta-RL controls?

This question remains unproven. Do not start a new architecture before the local Crafter PPO ResNet baseline is qualified.

## Prior art: direct matches and boundaries

### 1. Failure memory across trials - Chen & Agrawal (ICML 2020)

Paper: https://proceedings.mlr.press/v119/chen20v.html
PDF: https://biases-invariances-generalization.github.io/pdf/big_18.pdf
Code / project: https://sites.google.com/view/learn-from-failures

The method keeps task-specific memory banks of failed trajectories from previous trials. A Transformer encodes trajectories; attention and gated aggregation condition the policy on the bank. The authors explicitly preserve older failures after the current policy improves, because a memory populated only by recent successes can lose recovery knowledge. They evaluate navigation and Procgen tasks; their training uses behavior cloning from expert demonstrations to speed training, with failure memory used for adaptation.

**Overlap with Fuckit:** cumulative use of past failures, temporal trajectory memory, recovery across trials.

**Boundary:** task-specific banks and a fixed training task family; not evidence of peer-to-peer transfer across unknown dynamics or autonomous invention of temporal abstractions. It is a strong failure-memory control, not a novelty gap.

### 2. Social learning from other agents - Ndousse et al. (ICML 2021)

Paper: https://proceedings.mlr.press/v139/ndousse21a.html
PDF: https://proceedings.mlr.press/v139/ndousse21a/ndousse21a.pdf
Environment/code: https://github.com/kandouss/marlgrid

Vanilla model-free RL and imitation learning did not reliably exploit social cues in their sparse-reward multi-agent tasks. Their social learner adds a model-based auxiliary loss that predicts the next observation/state from the current observation and action. This supplies a learning signal even when the observer receives no task reward from another agent's behavior. Agents are not directly given other agents' states/actions or labels for which entities are experts. Mixing social and solo training reduces dependence on experts; the paper reports transfer to novel environments containing different experts.

**Overlap:** learning from others without direct privileged access, predictive world-model signal, solo/social training, transfer to changed environments.

**Boundary:** the core signal is observation of other agents' behavior, not an archived causal explanation of another organism's failures. The environment is deliberately designed to make individual exploration costly and social cues useful. This is a strong model-based social-learning control; simply adding peer demonstrations would not be a new contribution.

### 3. Replay for continual RL - CLEAR and 3RL

CLEAR: Rolnick et al. (NeurIPS 2019), https://proceedings.neurips.cc/paper_files/paper/2019/hash/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Abstract.html

CLEAR combines off-policy replay and behavioral cloning from replay with on-policy updates to retain plasticity. It is a required conceptual control for continual replay and forgetting, not a new Fuckit mechanism.

Task-agnostic 3RL: Caccia et al. (CoLLAs 2023), https://proceedings.mlr.press/v232/caccia23a.html

3RL studies recurrent replay-based continual RL without requiring explicit task labels and evaluates on Meta-World's 50 tasks. This is relevant to transfer without a hand-authored task identity. A future Fuckit comparison must not mistake generic recurrent replay for a new mechanism.

### 4. Goal-conditioned temporal composition in Crafter - AMAGO (ICLR 2024)

Paper: https://openreview.net/pdf/6ffd1eb5dc0bd2b144d5d0309763b3ed5e114e8b.pdf
Code: https://github.com/UT-Austin-RPL/amago
Paper-era method: AMAGO, Grigsby, Fan and Zhu.

The paper adds a directed Crafter setting with goal instructions assembled from the 22 achievements plus coordinate-based travel/place goals. Instructions have 1-5 steps; the full instruction is visible to the agent. Off-policy hindsight instruction relabeling reuses achieved subgoals and can create longer exploration plans. Ablations show that memory, relabeling, multi-goal instructions and visibility of the full instruction matter for difficult tool-making tasks. The pixel-CNN version performs similarly on individual goals but is about 9 percentage points worse on the full instruction distribution than the texture-token variant. The paper reports 76.5% for collecting iron and 0% for collecting diamond in its pixel table; its authors describe a persistent exploration barrier around finding iron.

**Overlap:** temporal composition, long context, multi-step goals, hindsight learning, adaptation to new procedurally generated Crafter worlds.

**Boundary:** the goal vocabulary, achievement semantics and instruction composition are hand-specified. This is not autonomous invention of abstractions or cultural transfer of failure knowledge. It is a strong goal-conditioned temporal-learning reference. Current AMAGO repository main is commit `54c25ab6da9371614c47352f569a56c0fe938d3b`; its current examples do not include a Crafter entry, so it is not assumed to be plug-and-play.

### 5. Hard-negative generation and failure filtering - recent adjacent work

Co-Evolving Agents: Jung et al. (arXiv:2511.22254, v5 dated 2026-09-29), https://arxiv.org/abs/2511.22254 and https://yeonsungjung.github.io/projects/co-evolving-agents/

A target agent co-evolves with a failure agent that learns to generate higher-reward trajectories that still fail. The target uses these hard negatives in preference training. Evaluated on online shopping, scientific reasoning and SQL, not embodied control. This is direct prior art for co-evolving failure producers; the project page still says code coming soon.

NexGRPO: Guo et al. (ACL 2026), https://aclanthology.org/2026.acl-long.1682/

For verifiable LLM rewards, random failure replay is ineffective because failures are heterogeneous. The method filters by confidence and samples boundary failures structurally close to correct solutions. This is not a Crafter/RL baseline, but it reinforces an important control requirement: indiscriminate negative replay is not enough; failure selection must be tested against matched random and replay controls.

## What prior Fuckit results actually establish

- v0.7b: outcome visibility, including failures, improved a predictive task over censoring failures. This is evidence for information value, not evidence that a neural policy can convert arbitrary peer failures into transferable skills.
- v0.24: temporal-rule transmission reached 97.07% in the tested setup, but used a public event interface and a fixed temporal predicate grammar. Its matched exact replay is a classical control.
- v0.25: intervention-induced directions were explained by ordinary PCA/clustering controls; compound and remixed tests failed.
- v0.26: dynamic computational memory lost to simpler exact controls in all tested demand regimes.
- Crafter is the first selected external interactive benchmark in this continuation. It randomizes world layouts and resource locations; its 22 achievement success rates and geometric-mean score test a broad skill spectrum under a 1M-step budget. Different world seeds alone are not a changed transition law and must not be reported as cross-environment transfer.

## Immediate experiment gate: qualify the existing baseline cheaply

The pinned local runner is `experiments/crafter_ppo_resnet.py`, official PPO ResNet components pinned to Achievement-Distillation commit `9abbce6459a9208a5c0132ae9f38c5c05ca4d543`. It passed CPU simulator/checkpoint parity in CI and one owner-side RTX 3090 smoke update. The smoke is only technical qualification, not a competence result. The last smoke sampled system RAM at 98%, so do not start if less than 8 GiB host RAM is free.

To reduce the risk of another multi-hour run, the next owner-side step is a 900-second staged training tranche using the already-passed smoke report. The runner checkpoints every eight updates and reports partial-budget status; the tranche is a learning-curve/operational sanity check, not final baseline qualification. Use a fresh output directory and preserve the smoke report. If the run is stable and the 100k/250k checkpoints are plausible relative to the archived public curves, resume the same output directory with a larger cumulative `--max-seconds`; only then consider the full three-seed 1M-step qualification. The existing final gate remains unchanged. No run has been started by this research checkpoint because this chat has no access to the owner's RTX 3090.

## Next research question after baseline qualification

Do not implement this yet. If the baseline passes, preregister one matched experiment around a changed-task stream and peer knowledge transfer. Controls must include at least:
- solo learning;
- equal-budget replay of the learner's own failures;
- peer success-only replay;
- peer success+failure replay with labels;
- a social predictive-model auxiliary loss (Ndousse-style);
- a replay/continual-learning control (CLEAR/3RL-style where technically comparable);
- a matched failure-selection control (random vs hard/boundary negatives).

The candidate may differ only by autonomously selecting and extracting predictive/causal temporal structure from peer evidence, then validating it on a held-out task/dynamics shift. Keep task/goal information, interaction counts, replay bytes, gradient/update counts and all-in wall/compute budget matched. Evaluate both immediate transfer and performance after peers are removed. A failure is useful only if it changes future action selection or reduces interactions to a held-out goal, not merely if it improves next-frame prediction.

Predeclare:
- independent seeds and held-out environment dynamics, not just new map seeds;
- a frozen evaluation set never used for memory selection;
- per-task success, aggregate score, catastrophic forgetting and recovery after failure;
- transfer sample-efficiency (interactions to fixed competence) and all-in compute/wall time;
- memory size, data ingestion, model training, validation and peer-generation costs;
- stop if no meaningful advantage over the strongest information-matched classical/social-learning control.

No novelty, general intelligence or efficiency claim is made by this research note.
