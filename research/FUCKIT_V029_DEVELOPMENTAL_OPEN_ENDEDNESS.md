# Fuckit v0.29 - developmental evolvability and open-ended cognition

Date: 2026-12-17
Status: research and experiment design only. No training or benchmark run has been started.
Branch: `v029-developmental-open-endedness`
Base: `main@1aa35b5158032aa7969f9327c11829eab72c7de4`

## Return to the original objective

Fuckit is not a Crafter agent, a PPO optimization project, an ARC solver, or a fixed symbolic reasoner. The research object is an evolving digital organism and population whose cognitive machinery can develop, change, and accumulate discoveries across individual lifetimes and generations.

The long-term target has three coupled inheritance/development channels:
1. **Genetic:** heritable developmental rules that construct and modify the organism's cognitive machinery, not a fixed hand-authored list of cognitive operators.
2. **Individual:** experience-dependent plasticity, memory, self-directed acquisition, and restructuring of internal representations.
3. **Cultural:** transfer of useful discoveries and counterexamples among peers and generations, with provenance and the ability to revise inherited beliefs.

The project must demonstrate these mechanisms, not merely describe them. Open-endedness is an empirical claim requiring sustained production of new, useful, nonredundant capabilities, not a rising reward curve on one fixed task.

## What the repository says we have actually established

Evidence-led consolidation after v0.26 records:
- v0.3: competitive specialization in a small fixed contest, not general intelligence.
- v0.4: developmental DNA/tool/provenance fixtures were engineering evidence only; autonomous growth, cultural composition and external teaching were unverified.
- v0.5: mixed plasticity tests; v0.6's classical switch mixture did not beat its controls.
- v0.7b: full peer outcome labels improved a contextual bandit over censoring failures, but did not show a neural organism turning arbitrary peer failures into transferable skills.
- v0.8: ARC prototype had no real-task breakthrough; a fixed primitive library and exact recolor shortcut were present.
- v0.10-0.18: many gains were explained by classical composition, contextual synthesis or exact controls.
- v0.19-0.21: fixed language/operator search did not establish general reasoning.
- v0.22-0.23: event abstractions, adaptive memory and active acquisition showed limited, task-bound effects; no cultural transfer or self-invented cognitive machinery.
- v0.24: temporal evidence accumulated across generations, but a classical version-space learner exactly reproduced the candidate. The event grammar and candidate plan interface were supplied.
- v0.25: paired intervention directions were recoverable in a favorable linear setting; classical incremental clustering matched, and compound/remixed tests failed.
- v0.26: dynamic computation cache lost to exact baselines.
- v0.27 Crafter PPO: a single completed seed reached 1,003,520 steps and frozen score 21.49; it learned basic crafting but achieved zero iron/diamond. This is a task competence reference only, not a Fuckit result and not a qualified three-seed baseline.

Do not repackage any of these results as proof of evolving intelligence.

## Research screen and prior art

### Open-ended evolution and coevolving challenges

- Wang et al., **POET** (GECCO 2019), https://doi.org/10.1145/3321707.3321799. Maintains a population of environment-agent pairs, mutates environments, applies a minimal criterion, promotes behaviorally novel challenges, and transfers solutions between niches. This directly rules out novelty claims for coevolving challenges and solutions, quality-diversity archives, minimal-criterion admission, or cross-environment policy transfer alone.
- Wang et al., **Enhanced POET** (ICML 2020), https://arxiv.org/abs/2003.08536. Adds PATA-EC behavioral ranking as a domain-general environment novelty measure, improved transfer gating, expressive CPPN environment encoding, and an open-endedness measure. Any Fuckit system that only evolves environments and transfers controllers is close prior art.
- Dolson et al., **MODES Toolbox** (Artificial Life 2019), https://doi.org/10.1162/artl_a_00280. Provides metrics for change, novelty, complexity and ecological potential, tested on NK landscapes and Avida. A rising score or raw genome length is not enough; evolutionary activity and novelty must be measured independently.
- Stanley et al., **Open-endedness: The last grand challenge you've never heard of** (2017), https://arxiv.org/abs/1705.10971. Motivates open-ended search as a distinct objective from optimization and quality diversity. It is a framing paper, not evidence that a specific algorithm achieves open-endedness.

### Development, evolvability and learning as inheritance

- Snell-Rood et al., **Developing the genotype-to-phenotype relationship in evolutionary theory** (2023), https://doi.org/10.1111/ede.12434. Development includes genome, space, time, signal-response networks, plasticity and niche construction; a genome is not simply a direct blueprint for a fixed phenotype.
- **What does evolution make? Learning in living lineages and machines** (2025), https://pubmed.ncbi.nlm.nih.gov/40500652/. Reviews the relationship between evolution and learning, treating genomes as generative models and development as an intermediate computational process that enables plasticity and robustness. It motivates the genotype-development-learning loop, but does not supply an algorithmic solution for digital organisms.
- Laland, Oudman & Toyokawa, **How Learning Affects Evolution** (2022), https://doi.org/10.1017/9781108917230.016. Reviews learning as extra-genetic inheritance, plasticity-first evolution, niche construction and developmental bias.
- **Evolutionary transitions in learning and cognition** (2021), https://pmc.ncbi.nlm.nih.gov/articles/PMC7935133/. Frames major transitions in how information is integrated, stored and transmitted, from basic neural learning through hierarchical representation to cultural learning. This motivates measuring changes in information integration, not only task scores.

## The gap we should test - not claim as novel

POET evolves the challenge-solver ecology; developmental biology and AI-GA work motivate a genome that specifies a process of constructing and changing a cognitive system. The project question is:

> Can selection discover heritable developmental rules that make individual Fuckits increasingly capable of acquiring, restructuring, and transferring cognitive mechanisms - such that lineages become more evolvable and continue producing useful new competencies under changing, self-generated challenges, rather than merely accumulating task-specific policies?

The hypothesis is not that genomes get larger, neural networks get bigger, or rewards rise. The candidate must demonstrate a measurable improvement in the ability to acquire *new kinds of competence* after environmental shifts, including capabilities that were not present in the ancestor's behavioral repertoire.

## Design principles before implementation

1. **No fixed cognitive operator catalogue.** Genome may encode developmental programs, connectivity/growth rules, plasticity schedules and memory organization, but the experiment must not reward a predefined set of named reasoning operations.
2. **Keep the world and cognition co-adaptive.** Environments can mutate in ways that create new behavioral demands; organisms can modify their own niches through persistent actions. This must not collapse into POET with a relabeled controller.
3. **Separate three inheritance channels.** Genome-only inheritance, individual lifetime learning, and cultural transfer must be independently ablated.
4. **Preserve failures with provenance.** A peer's failed experience is evidence, not an instruction to copy. Inherited claims must be revisable when the new organism's world contradicts them.
5. **Measure capability novelty, not syntax novelty.** New weights, longer genomes, new programs or environment descriptors are not capabilities. A capability counts only if it yields a reproducible behavior on held-out instances and remains useful after the originating teacher/peer is removed.
6. **Charge all costs.** Genome construction, lifetime learning, peer communication, validation, environment generation, maintenance and resets all count in wall time, interactions and compute.
7. **Strong controls first.** Compare against POET/Enhanced-POET-style challenge-solver coevolution, quality-diversity archives, fixed learner with the same environment curriculum, learned plasticity with fixed architecture, evolved developmental rules without culture, culture without evolved development, and matched random mutations.
8. **No Crafter-specific shaping.** Crafter remains an external competence probe at most. It cannot define the organism's cognitive architecture or the project's success metric.

## Proposed first experiment - a falsifiable developmental-evolvability assay

Do not start a large population run immediately. First build a short, deterministic, CPU-first assay with a tiny artificial organism and a family of procedurally generated causal environments. The assay is a mechanism test, not a claim of open-ended evolution.

### Organism

- Genome is a variable-length developmental program interpreted at birth and during life. It constructs a recurrent information-processing network and controls local plasticity / structural growth. The developmental interpreter is deliberately minimal and generic; no task-specific operations.
- Organism receives observations and actions through a fixed low-level I/O channel. No semantic task labels or privileged hidden state.
- Within lifetime it can change internal weights, memory and connectivity through inherited plasticity rules.
- Optional cultural channel carries bounded, provenance-tagged evidence summaries from other organisms. A summary can represent both successes and failures; the recipient must test and may reject it.
- Reproduction transmits genome. Learned state and culture are separate, selectable transmission channels, not silently merged into genes.

### Environment ecology

- Begin with a small set of deterministic partially observed worlds with common low-level interface but different causal dynamics, temporal dependencies and resource constraints.
- World mutations are generated from a generic grammar of state-transition compositions, not a list of target skills. The grammar is part of the simulator's formal substrate, not exposed as a task-specific reasoning vocabulary to organisms.
- New worlds must induce different rankings among existing organisms (POET/PATA-EC-style behavioral novelty is a baseline), and must be solvable by at least some population members. Reject trivial, impossible and duplicate worlds.
- Persistent organism actions can alter a small part of their future environment (niche construction), with construction, maintenance and reset costs charged.

### Minimal factorial arms

A. Fixed architecture + individual learning only.
B. Evolved developmental genome + individual learning.
C. Evolved developmental genome + individual learning + peer culture (success and failure).
D. Evolved developmental genome + peer culture, but no within-lifetime plasticity.
E. POET/QD-style environment-solver coevolution with fixed learner.
F. Same as C, but peer failure evidence removed.
G. Same as C, but cultural evidence is shuffled between unrelated contexts.
H. Random developmental mutations with no selection on evolvability.

All arms share environment seeds, evaluation tasks, interaction budget, reproduction opportunities and compute budget. If the full factorial is too expensive, first run a small pilot to estimate variance and prune only with predeclared rules, not after seeing favorable results.

### Primary measures

- **Evolvability:** expected number of distinct new held-out competencies acquired per fixed interaction/compute budget after a task/dynamics shift.
- **Transfer:** zero-shot and few-shot performance on a changed causal rule, with peers removed.
- **Developmental change:** measurable functional change in network topology, memory organization or plasticity dynamics, not just genome edit distance.
- **Cultural accumulation:** lineage improvement over generations compared with genome-only and individual-only arms; separately quantify success-derived and failure-derived information.
- **Open-ended activity:** MODES-style change, novelty, complexity and ecological potential, with capability-level novelty and phylogenetic provenance. Report saturation and stagnation.
- **Robustness:** ability to detect and revise inherited knowledge after a causal rule changes; track negative transfer.
- **Total cost:** all simulator interactions, updates, genome interpretation, culture transmission, verification, environment generation, wall time and peak RAM/VRAM.

### Stop / go gates

- First technical gate: deterministic reproduction, valid lineage records, no leakage of hidden state or evaluation feedback, and exact replay of all environment transitions.
- First scientific gate: the candidate must outperform the strongest matched control in *new competencies acquired per total cost*, with a positive paired confidence interval across independent lineages and held-out environment families.
- Transfer gate: benefit remains after peers are removed and after a causal rule changes; mere imitation or memorization fails.
- Open-endedness gate: capability novelty and complexity continue across later generations without immediate saturation, while viability and competence remain above a minimal criterion.
- Reject if gains disappear against POET/PATA-EC, MAP-Elites/QD, learned-plasticity, or equal-budget replay controls; reject if only genome length, model size, reward, or environment difficulty rises.
- No arbitrary "10x" or "100x" threshold without a measured baseline cost fraction and a defensible ceiling.

## Immediate next action

Before coding the assay, inspect and reuse the existing v0.4 developmental DNA/provenance fixture and the v0.3 population/evolution harness. Identify exactly what can be retained, what was only a mock, and what was already disproven. Then write one executable technical qualification that tests genotype -> developmental phenotype -> lifetime plasticity -> reproduction/inheritance -> held-out adaptation, with a tiny deterministic population and no GPU requirement. This is the first action; do not jump to Crafter, large PPO, or a new hand-authored operator language.

## Current decision

**GO: research and implement the small developmental-evolvability assay.**
**NO-GO: large-scale open-ended run, claims of emergent intelligence, or full population training until the technical and scientific gates pass.**

This is a research direction, not a claim of novelty or achieved open-endedness.


## Local predecessor audit - v0.3 and v0.4

Source inspection on the v0.29 branch:

- **v0.3** (`experiments/fuckit_v03_fixed.py`): GPU vectorized population of recurrent controllers with sparse connectivity masks, inherited genome tensors, within-life fast-weight plasticity, resource competition, and an optional public board. Selection is by end-of-life energy. The audit (`fuckit_v03_audit.py`) established specialization/competitive advantage under matched duels, not general intelligence. The genotype is a fixed tensor schema; it does not encode a developmental program that can grow/change the controller's topology during life. Social board is not demonstrated as reliable cultural accumulation.
- **v0.4** (`experiments/fuckit_v04_core.py`, `fuckit_v04_experiment.py`): adds a bounded developmental interpreter (`grow/wire/type`) that can construct different recurrent register graphs from DNA, separates genotype, developed brain, personal state and culture artifacts, records artifact provenance and supports checkpoint/restart. But the v0.4 experiment explicitly uses scripted agents, has no autonomous structural plasticity during life, and does not run an evolving population discovering developmental programs. Its executable tools are a finite fixed opcode set; the domain is finite 256-element register transformations. The v0.4 spec calls this a finite-domain program-search gate, not a full artificial-life simulator.
- **Consequence:** v0.29 must not rebuild v0.3 ecology or re-label v0.4's `grow/wire/type` fixture as emergent intelligence. Reuse v0.4's safe developmental interpreter, provenance, immutable artifacts and checkpoint ideas as engineering substrate only. The first new scientific variable is whether organisms can *discover and evolve the developmental process itself* under selection for future adaptability, not just evolve parameters or replay scripted DNA.

### Revised first qualification (narrow, testable)

Before any open-ended ecology, make a small deterministic **developmental plasticity assay** by extending the v0.4 core:
1. Define a tiny genome that expresses a bounded developmental program and a separate within-life plasticity rule. Do not hard-code the target topology or target update rule.
2. Start from a minimal common ancestor genotype. Mutations can alter developmental instructions and plasticity parameters. Verify by lineage that mutation can change the developed graph/function, not merely scalar weights.
3. Give organisms a sequence of short, partially observed tasks with hidden causal rule changes. Evaluation tasks use held-out rule compositions and changed observation mappings; no task IDs or target programs.
4. Compare inherited-development + lifetime plasticity against (a) fixed architecture + equal-budget learning, (b) evolved static architecture with no lifetime plasticity, (c) lifetime plasticity but no inheritance of developmental changes, and (d) random mutation without selection on post-shift adaptation.
5. Primary measure is **post-shift acquisition rate**: new held-out competencies gained per total interaction and wall-clock budget after a rule/interface change. Secondary measures: topology/function changes, retention, recovery after misleading evidence, lineage diversity, and capability novelty confirmed by held-out behavior.
6. Only after this assay passes should cultural transfer and coevolving environments be reintroduced as independent factors. This avoids confounding developmental evolvability, peer culture, and environment novelty in one huge experiment.

The v0.29 qualification is CPU-first and tiny by design. Its purpose is to falsify the genotype-development-plasticity hypothesis cheaply, not to maximize a score. If a strong ordinary meta-learning or evolutionary architecture control matches it, record equivalence and do not scale.
