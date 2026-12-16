# Prior art and research map

This is a historical research index, not a newly exhaustive literature review. Re-open primary methods and current literature before each new design. The v0.4 specification contains additional precise citations: experiments/FUCKIT_V04_SPEC.md. Unlinked entries below are search leads, not verified claims of novelty.

## Biological inspiration
- [Evolution of human intelligence](https://en.wikipedia.org/wiki/Evolution_of_human_intelligence), overview of competing ecological, social, energetic and cultural hypotheses.
- [Evolution discussion](https://www.reddit.com/r/evolution/comments/1o7b32u/what_exactly_drove_humans_to_evolve_intelligence/), brainstorming only, not primary evidence. Path dependence and changing selective pressures inspired the project.
- Richard Potts, Variability Selection: environmental variability can favor flexible adaptation. Flinn, Geary and Ward (2005), ecological dominance-social competition: social challenges can become important after ecological constraints loosen. Cultural Brain Hypothesis (2018): feedback between socially acquired knowledge and selection for brain capacity. These are hypotheses/models, not a proven linear sequence. Ecological/energetic alternatives matter.
- Human vs LLM, fly connectome, mushroom bodies, ring attractors, multiple timescales, local plasticity, predictive coding, replay, compositional operators. The attractive general idea of state and biological credit assignment is not new; biological efficiency cannot be assumed transferable to GPU.
- Animal intelligence inspiration: sensing, memory, adaptive learning, external memory, social learning, tool innovation, cooperation, planning, and generational culture. Preserve the concepts, not copyrighted video transcript.

## Compute and learning
- Baur-Strassen theorem: differentiating a fixed arithmetic computation can have constant-factor overhead. Merely replacing backprop does not guarantee orders-of-magnitude cost reduction at fixed forward pass and steps. Reduce amount of work, unnecessary learning, or exploit problem structure.
- Prior art investigated: state-space models, DFA, predictive coding, CMP, PRISM, local learning, continual learning and dynamic sparse computation. These are search topics; compare their exact costs/scale and negative results rather than assuming a biological method is new.
- Miconi et al., [Differentiable plasticity](https://arxiv.org/abs/1804.02464), and evolved plastic learning work (ICML 2023 search lead). v0.5 uses a plastic recurrent controller inspired by this; not a novel learning principle.

## Evolution, competition and ecosystems
- AutoML-Zero, HyperNEAT/embryogeny, gene regulation, Avida, AlphaEvolve/FunSearch, LLM-POET, XLand, POET, PAIRED. Established evolved programs, indirect genome encodings, coevolving environments and curriculum generation. Open-ended evolution remains unsolved; fitness cycling and specialization confound claims. Compare independent learners, archived generations, cross-play and total search cost.
- [JaxLife](https://arxiv.org/abs/2409.00853) programmable multi-agent environment with evolving controllers/tools and social behavior; prior review noted lack of within-life weight updates. No demonstrated general intelligence. Verify exact methods before reusing.
- [Artificial Generational Intelligence](https://arxiv.org/abs/2406.00392): prior review reported generational knowledge accumulation in-context and in-weights; need equal total cost, not merely equal experience.
- Global progress in competitive co-evolution (2025 search lead): improvement vs contemporary opponents does not establish global progress.

## Culture / negative experiences
- [Social learning preserves both useful and useless theories by canalizing learners' exploration](https://pmc.ncbi.nlm.nih.gov/articles/PMC11775619/): culture can limit exploration.
- [Trade-offs, control conditions, and alternative designs in the experimental study of cultural evolution](https://pubmed.ncbi.nlm.nih.gov/39556742/): prior review noted repeated individual learning outperformed social groups in its task. Include immortal/restart controls.
- [Cultural evolution, social ratcheting and evolution of human division of labour](https://pmc.ncbi.nlm.nih.gov/articles/PMC11969390/): stylized model of limited individual memory/partial transmission, not a demonstration of general intelligence.
- [No Experts, No Problem: Avoidance Learning from Bad Demonstrations](https://proceedings.nips.cc/paper_files/paper/2025/hash/292451739ffc63510bc8aac64c9ad23f-Abstract-Conference.html): negative demonstrations are established research. Need to distinguish context-dependent failures and causal constraints, and test whether a failed approach becomes valid after conditions change.
- PNAS 2025 stable vs changing environments / transmission of procedures vs goals and causal relationships: historical search lead, precise bibliographic reference not retained; verify before relying on it.

## Tool synthesis / benchmark selection
- [Stitch](https://arxiv.org/abs/2211.16605), [DreamCoder](https://arxiv.org/abs/2006.08381): reusable program fragments and library induction already exist. Strong classical deduplicated search/composition control mandatory. v0.4 reversible DSL was trivial for exact MITM.
- Alchemy (DeepMind), XLand-MiniGrid, Crafter: established domains for state, exploration, planning, adaptation. Research their actual controls and sample costs.
- [Crafter paper](https://arxiv.org/abs/2109.06780), [implementation](https://github.com/danijar/crafter): 22 achievements, procedural survival, official protocol uses 1M interactions. Our short pilots not comparable to leaderboard. Crafter 1.8.3 observed cross-process nondeterminism fixed for our probe by runtime-only stable creature ordering; inspect preserved patch. Windows installation workaround PYTHONUTF8=1. GPU-native alternative Craftax is a research lead, not adopted.

## v0.6 adaptation diagnostic
- [Sakana AI, systematic evaluation of differentiable plastic recurrent networks](https://pub.sakana.ai/cmm/): compare strong recurrent and plastic controls; prior art, not a novelty claim.
- [Thompson sampling for nonstationary bandits](https://www.mdpi.com/1099-4300/27/1/51): explicit change detection and forgetting motivate nonstationary classical baselines. v0.6 uses RLS, logistic SGD and a timing-hypothesis mixture rather than claiming that a neural mechanism is uniquely adaptive. Full design and limitations in `experiments/FUCKIT_V06_SPEC.md`.

## v0.7 transfer across goals
Primary literature reviewed: [Environmental variability shapes the representational format of cultural learning](https://pmc.ncbi.nlm.nih.gov/articles/PMC12280920/), [Trade-offs and control conditions](https://pmc.ncbi.nlm.nih.gov/articles/PMC11621820/), [Avoidance learning](https://papers.nips.cc/paper_files/paper/2025/hash/292451739ffc63510bc8aac64c9ad23f-Abstract-Conference.html), [Successor features/GPI](https://proceedings.mlr.press/v80/barreto18a.html), [Doubly robust policy evaluation and learning](https://arxiv.org/abs/1103.4601). Outcome models and negative examples are established, not novel. See v0.7 spec for rationale and limitations.

## v0.7b complementary-label controls
[Cour et al. 2011](https://jmlr.org/papers/v12/cour11a.html), [Ishida et al. 2017](https://proceedings.neurips.cc/paper/2017/hash/1dba5eed8838571e1c80af145184e515-Abstract.html), [Ishida et al. 2019](https://proceedings.mlr.press/v97/ishida19a.html), [Wang et al. 2024](https://proceedings.mlr.press/v235/wang24ac.html). Complementary-label learning is established; source goals 0/1 make uniform complementary-label assumptions invalid here. Compare full label and exact observed-event marginal likelihood with classical kernel logistic regression.

## 2026-12-16 architectural reset: closest precedents
- [DreamCoder](https://pubmed.ncbi.nlm.nih.gov/37271169/): compositional program/library learning and neural search guidance. [Stitch](https://arxiv.org/abs/2211.16605): efficient corpus-guided library synthesis. Reusable executable abstractions alone are not new.
- [Learning programs by learning from failures (Popper)](https://arxiv.org/abs/2005.02259), [Learning logic programs by explaining their failures](https://link.springer.com/article/10.1007/s10994-023-06358-1): hypothesis constraints and failure explanations are established.
- [Conflict generalisation in ASP](https://www.cambridge.org/core/journals/theory-and-practice-of-logic-programming/article/conflict-generalisation-in-asp-learning-correct-and-effective-nonground-constraints/C9617CE94BD01506B040821F3DA7BF08): generalize learned nogoods for reuse in future instances. Failure-derived transferable constraints alone are not novel.
- [Artificial Generational Intelligence](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6df3a719d99bd2479c04114d357003d0-Abstract-Conference.html): cultural accumulation in RL. No assumption that generational transmission beats an immortal learner at equal cost.
These are primary-paper abstract/method search results, not an exhaustive novelty review or reimplementation. Candidate v0.8: jointly learn, verify and revise executable skills and their contextual failure/applicability rules over lifetimes, measure actual all-in cost. Detailed baseline qualification required before code.

## v0.8 breakthrough screening on external tasks
[DreamCoder](https://pubmed.ncbi.nlm.nih.gov/37271169/), [PROBE](https://lacuna.tiptreesystems.com/work/just-in-time-learning-for-bottom-up-enumerative), [LAPS](https://proceedings.mlr.press/v139/wong21a.html), [ARGA](https://arxiv.org/abs/2210.09880), [vector symbolic algebras for ARC](https://www.nature.com/articles/s44335-026-00100-5), [counterexample-guided observational equivalence graphs](https://repositum.tuwien.at/handle/20.500.12708/230505). Learned libraries and search heuristics are established; no novelty claim. [ARC-AGI-2](https://github.com/arcprize/ARC-AGI-2) and [evaluation guide](https://arcprize.org/guide/1): only training split used for prototype, official eval uninspected. [ARC-AGI-3](https://arxiv.org/abs/2603.24621), [graph exploration](https://arxiv.org/abs/2512.24156) future interactive benchmark, not run. See spec for limits.

## v0.9 preliminary research screen (no experiment)
[Predicate invention for bilevel planning](https://arxiv.org/abs/2203.09634), [Embodied Active Learning of Relational State Abstractions](https://proceedings.mlr.press/v232/li23a.html), [Planning Abstractions from Language](https://proceedings.iclr.cc/paper_files/paper/2024/hash/0f93c3e9b557980d93016671acd94bd2-Abstract-Conference.html), [LILO](https://proceedings.iclr.cc/paper_files/paper/2024/hash/819cebb05f993840e8a52d7564c5c282-Abstract-Conference.html). Inventing predicates, learning symbolic action models and compressing reusable programs are existing research, not a breakthrough by themselves. Abstract-level preliminary screen only. Do not equate adding hand-designed ARC operators with invention. Before proposing v0.9, identify a distinct mechanism and a test where amortized discovery plus execution cost could plausibly beat matched strong representation/model-learning baselines at equal quality. No new experiment approved or implemented in this checkpoint.

## v0.9 breakthrough research checkpoint
See `research/V09_BREAKTHROUGH_SCREEN.md` for verified literature links, overlapping mechanisms, adverse baselines and analytical 100–1000x cost filter. Self-adjusting computation, sparse causal mechanism transfer, CAMPs, CEGAR, generalized planning with soundness conditions, iSAM2 and incremental SAT/#SAT are established. No distinct validated breakthrough mechanism found; do not implement a known technique under a new name. Research-only, no run.

## v0.9 iteration 2: active information acquisition
See `research/V09_ACTIVE_INFORMATION_SCREEN.md`: automatic reformulation, hidden tractable backdoors, learned constraints, active causal design, adaptive automata learning, compositional contracts, group testing, active synthesis queries and robot scientist prior art. Analytical example exposes query-count vs actual work confound; no breakthrough candidate or experiment.

## v0.9 iteration 3: self-invented senses
See `research/V09_SELF_INVENTED_SENSES_SCREEN.md`. Metasensor (2025), earlier sensor evolution, learned measurement matrices, morphology/control co-design and adaptive materialized views overlap with our question. Optical encoder demonstrates task-specific ~123x reported per-image energy reduction in one system comparison, not digital general intelligence or all-in learning savings. Data-processing and Amdahl-style filters expose hidden measurement costs. No accepted mechanism.

## v0.9 iteration 4: changing learning complexity
See `research/V09_LEARNING_COMPLEXITY_SCREEN.md`: AutoML-Zero, AutoRobotics-Zero, DiscoRL, SynPlexity, AlphaEvolve, OOPS, Goedel Machines and PowerPlay. Disco103 discovery required 122,880 TPUv3 core-hours as reported, not comparable GPU-hours. Asymptotic improvements can have negligible practical gains; amortization filter rejects unsupported 100x claims. Research only.

## v0.9 iteration 5: problem-first evidence
See `research/V09_PROBLEM_FIRST_SCREEN.md` for current ARC-AGI-3 results, executable world models, SkillCache, compositional continual world models, CLE and InnovationEval. Selected unresolved problem: reusable compositional world knowledge with changing perception and dynamics, preserving earlier competence. No 100x evidence yet. Next measure achievable headroom, not another broad novelty screen.

## v0.9 iteration 6: compositional headroom
See `research/V09_COMPOSITIONAL_HEADROOM.md` for audited public benchmark budgets and throughput, conditional 1.933x step-count ceiling when only final composition learning is eliminated, and 51.72x minimum primitive-step reduction for a 100x total reference-step target. No matched-quality wall-time/trajectory cost decomposition found; no measured 100x gap. Research only.

## v0.9 iteration 7: acquisition cost
See `research/V09_ACQUISITION_COST_SCREEN.md`: PSE parallel symbolic enumeration reports ~10^4 expression-search and ~10x overall runtime gains, different denominators; SINDy-SHRED 17 min vs 24 min ResNet and 178 min PredRNN in reported comparison with lower error. GN-SINDy, active identification, FAE, WorldCoder, SRBench are strong precedents. No 100x all-in proof. PSE is an external GPU-native baseline, not a novel architecture.

## PSE qualification
See `research/V09_PSE_QUALIFICATION.md`: official code and release/dependency checks, Windows timeout and CUDA fallback limitations, reduced qualification plan. No empirical PSE results yet.

## v0.9 iteration 8: hypothesis families
See `research/V09_HYPOTHESIS_FAMILIES.md`: VSA, EGG-SR, SymRegg, knowledge compilation and exact-counting lower bounds, QUACQ, DRD, value equivalence, delayed sampling and incremental compilation. Compact hypotheses and goal-dependent inference are established; 24-bit example demonstrates structure-dependent savings and exact memory lower bound, not a new algorithm. No measured 100x gap.

## v0.9 evidence architecture design
See `research/V09_EVIDENCE_ARCHITECTURE.md`: evidence, partial mechanisms, revocable decision certificates, reusable experiment programs and verified culture. DRD, ABCI, ATMS, Adapton, incremental proof repair, cross-task active learning and unknown-structure causal learning are direct prior art. Explicit silent-change detection bound and all-in cost gate. No novelty or 100x claim.

## v0.9 evidence architecture headroom
See `research/V09_EVIDENCE_ARCHITECTURE_HEADROOM.md`: ABCI reported 120s per utility evaluation and 1200s estimated design phase (20 nodes, 500 observations, CPU); ArCO-GP, CAASL and GO-CBED already attack the bottleneck. CAASL training budget 216 A100 GPU-hours/model; no all-in matched timing. Blackwell equivalence is prior art. No 100x evidence.

## v0.9 constructive inference
See `research/V09_CONSTRUCTIVE_INFERENCE.md`: Abrupt-SINDy, LS-CS, FlashMeta, SemFix, AI Feynman, sparse interpolation, Getafix, learned abstractions and AMURTH. Single-monomial residual 25-probe example is already tractable for classical controls; correlated-input counterexample demonstrates nonidentifiability. No matched 100x evidence.
