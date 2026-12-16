# Mandatory operating instructions

Read CURRENT_STATE.md, DEAD_ENDS.md, EXPERIMENTS.md, RESEARCH.md and relevant source files before proposing work. This repository is the durable memory of Fuckit, not a marketing document.

## Goal
Find genuinely more compute-efficient intelligence (orders of magnitude, ultimately much more than 2-10x), not just an optimized LLM. Stateful brains, lifelong learning, digital developmental DNA, competition/cooperation, persistent culture, reusable tools and learning from others' failures. An existing local LLM may teach, but must not solve evaluation tasks on the organisms' behalf. One organism is a fuckit; plural fuckity.

## Non-negotiable workflow
- RESEARCH FIRST, every time. Independently search primary papers, code, closest precedents, negative results, scale and cost; inspect actual methods. Try to refute the idea yourself. Check whether a classical exact or heuristic solution trivially solves the domain BEFORE implementing or training. Do not claim novelty merely because no paper was found.
- Establish strong information- and budget-matched controls, independent train seeds and unseen test worlds/tasks. Predeclare metrics and stop/go criteria. Distinguish a technical qualification from a scientific result. Never inflate a pilot into evidence of intelligence or AGI.
- Measure total actual compute/wall time including exploration, failed attempts, teacher, learning, simulation, selection, verification and I/O. Report equal-quality cost and Pareto curves, not only sample counts or simulated metabolism. Account for all seed failures and negative results.
- Maximize useful throughput of the existing Windows PC, RTX 3090 24 GB, i9-9900K (8C/16T), 32 GB RAM. PyTorch CUDA native Windows, observed Python 3.10, torch 2.12.1+cu126, CUDA 12.6. No V100, no CPU neural training, no paid API. CPU environment simulation and orchestration are allowed. No WSL unless explicitly approved. Do not waste VRAM or saturate resources artificially; maximize completed useful interactions/second. Profile first; exploit multiple CPU workers, persistent pools, batching, low-copy/shared-memory communication, pipelining; test parity before changing experimental transport. Do not impose larger budgets merely to fill the GPU.
- Every slow stage must provide elapsed time, progress, ETA based on measured rate, throughput, CPU/GPU utilization, RAM/VRAM, ideally power and temperatures, at least every 5 seconds (including initialization/validation). Checkpoint safely and print output paths. Prefer short informative tests; experiments >5 h are unacceptable without explicit authorization. Default to bounded pilots.
- User wants runnable code and a concrete call to action, not repeated planning without deliverables. Keep scripts minimal, native Windows CMD-compatible, commands on ONE line with && where appropriate. Preserve original code/comments when patching. Syntax/CPU smoke tests are not GPU tests; say what was actually checked. Never assert a run occurred without evidence. User executes CUDA locally unless direct access exists; no Codex for now.
- Public repository by explicit owner permission. Never commit personal identifiers, absolute user-profile paths, secrets, third-party transcripts, unrelated projects, large reconstructible dependencies or artifacts. Preserve unique source, configurations, seeds, exact revisions/hashes, sanitized logs, essential results and conclusions. Keep new experiments in versioned directories or files; do not overwrite history.

## At each checkpoint / before context runs out
1. Add dated evidence to EXPERIMENTS.md with hypothesis, controls, setup, metrics, outcome, limitations, script/report paths and exact command.
2. Update CURRENT_STATE.md (what is known, what remains, single next action); update DEAD_ENDS.md for rejected directions and RESEARCH.md for new papers/negative evidence; keep IDEAS.md for untested ideas.
3. Commit source and any available sanitized evidence. Verify resulting commit/ref, disclose missing artifacts and unknowns. Do not promise future background updates. A later chat should be able to continue using this repo alone.

## Research-only checkpoints
Owner reiteration (2026-12-16): always preserve research and findings in this repository, including discarded ideas, source links, assumptions, analytical bounds, unresolved issues, and negative or inconclusive results. Do not wait until code or experiment exists. Record the next concrete action and verify the commit; no claim of novelty or background work.
