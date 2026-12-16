# Open hypotheses and next tests

Ideas, not proven results. Before coding, apply AGENTS.md.

1. State rather than expanding textual context: hierarchical persistent state, episodic/semantic memory, sparse updates, compaction and retrieval. Compare strong stateful baselines and total cost at equal competence. Distinguish fast recurrent state, plastic synapses and durable knowledge.
2. Developmental DNA that describes construction/learning rules, not a fixed feature mask. Growth/pruning and local plasticity over lifetime, versioned bounded execution. Test whether a changed genotype genuinely changes mechanism and whether development generalizes; compare with direct parameter evolution, fixed architecture, and lifelong learner.
3. Coevolving ecosystem: pressure shifts from ecological survival to tools, social competition/cooperation, and culture as competence increases. Organisms can modify safe sandbox affordances and generate problems for each other. Not a fixed hand-authored progression or proof of human evolution. Avoid rewarding only specialized fitness; cross-play with archived lineages, held-out environments, and retention.
4. Cumulative culture: artifacts reusable after parent death, can compose into new capabilities. Independent discovery remains possible. Match information budget and teacher/search/learning costs. Compare no-culture, success-only, causal success+failure, selective culture, fixed social policy, restart, immortal, and strong classical library learner.
5. Learn why another failed, not merely copy its failed action. Preserve action, context, consequence and provenance. Test matched counterfactual where the same failure becomes valid under a rule change; measure avoided redundant errors, corrected beliefs and negative transfer. A failure is not always intrinsically bad.
6. Local LLM as teacher to accelerate exploration with verified demos, explanations and counterexamples, never test-time solver. Count calls/tokens/time, hold out new combinations, compare deterministic teacher and equally informative non-LLM controls. Existing v0.4 deterministic demo experiment does not validate this.
7. Plasticity in Crafter: current results mixed; evaluate a task explicitly requiring within-life adaptation to unseen latent rule changes. Matched frozen/disabled and standard RL controls; report retained capability and adaptation curve. Do not assume a generic Crafter score is a measure of adaptive learning.
8. Performance: qualify shared-memory batched observations, efficient vectorization, overlapped independent rollout collection, reuse world generation where semantically valid, or a faithful faster simulator. Profile end-to-end train/validation, time breakdown, CPU/GPU utilization and memory. Preserve trajectory parity for transport-only changes. Test larger batches only as new controlled configurations.

## v0.9 hypothesis status
Self-revising units of reasoning with cost-aware verification and revision across structural shifts are a research question, not an accepted novel architecture. See `research/V09_BREAKTHROUGH_SCREEN.md`. Incremental computation, abstraction learning and modular causal transfer overlap substantially. Do not implement until a distinct algorithm and a defensible equal-quality cost bound against strong reuse baselines exist.

## v0.9 iteration 2
Research question only: self-invented measurement/intervention interfaces that create new observables, rather than selecting existing features or experiments. Prior art and all-in cost bound unresolved; do not implement before adversarial screen. See `research/V09_ACTIVE_INFORMATION_SCREEN.md`.

## v0.9 iteration 3
Self-invented sensing overlaps Metasensor and learned measurement operators. Research-only next question: can a learner discover a structural property that changes the asymptotic complexity of its own learning algorithm, rather than merely selecting a predefined optimizer? Novelty and cost bounds unresolved. See `research/V09_SELF_INVENTED_SENSES_SCREEN.md`.

## v0.9 iteration 4
Self-modifying learning algorithms overlap AutoML-Zero, AutoRobotics-Zero, OOPS and Goedel Machines; no standalone novelty. Shift to problem-first research of a defensible tractability gap and total-cost bound, rather than inventing names for known mechanisms. See `research/V09_LEARNING_COMPLEXITY_SCREEN.md`.

## v0.9 iteration 5
Focus on a measured problem rather than architecture names: continually discover composable world mechanisms as observation and action dynamics change, retaining prior competence. Headroom audit against strongest baselines with equal observations and all-in cost before designing an algorithm. See `research/V09_PROBLEM_FIRST_SCREEN.md`. Not a novelty or efficiency claim.

## v0.9 iteration 7
Use PSE as external GPU-native symbolic-discovery baseline, if qualified. Seek a mechanism that learns which computational candidates need not be generated at all across novel structures; no novelty or efficiency claim. The acquisition-cost screen gives quantitative constraints and rejects confusing component speed with end-to-end cost. See `research/V09_ACQUISITION_COST_SCREEN.md`.

## v0.9 iteration 8
Unresolved mechanism families plus revocable decision certificates are a design question, not a new architecture claim. Closest methods and explicit counterexample in `research/V09_HYPOTHESIS_FAMILIES.md`. Need a distinct algorithm addressing unknown dependency structure and changing goals, with equal-quality all-in cost headroom.

## Evidence-driven intelligence v0.9
Maintain evidence, mechanism families, conditional decision proofs, reusable experiment programs and culture; couple counterexample-driven acquisition with cross-task recertification value. See `research/V09_EVIDENCE_ARCHITECTURE.md` for exact decision condition, invalidation, prior art, hard counterexample and qualification. Design hypothesis only.

## Constructive inference operator
Learn a conditional discrepancy-to-edit-set and discriminating experiment operator from own/shared evidence, revisable after counterexamples. Do not assume known inverse semantics or oracle factor labels. Compare existing sparse correction, symbolic repair, learned repair and shared structure learning; no novelty or efficiency claim. See `research/V09_CONSTRUCTIVE_INFERENCE.md`.

## v0.10 learned executable reductions
Durable units are guarded executable problem-to-solver transformations with decode and independent verify procedures. Organisms compose, test and invalidate these reductions, learn when to use them, and share successes/failures. See `research/V010_LEARNED_REDUCTIONS.md`. Design only, close prior art, not a novelty or breakthrough claim.
