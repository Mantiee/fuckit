#!/usr/bin/env python3
"""Fuckit v0.29: tiny CPU developmental-evolvability assay.

A genome is a bounded developmental program that constructs threshold features
and sets an inherited plasticity rate. A newborn gets the developed features
but no learned readout state. During life, only the readout is plastic.
The environment returns one-bit feedback after each action.

This is a falsifiable mechanism assay, not open-ended evolution or AGI.
No GPU, network, external packages, or hidden target access by the organism.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import statistics
import time
from pathlib import Path

BITS = 6
NODES_MIN, NODES_MAX = 2, 24
GENERATIONS = 18
POPULATION = 32
TASKS_PER_LIFE = 5
TRAIN_EXAMPLES = 96
EVAL_EXAMPLES = 256
SHIFT_CHECKPOINTS = (0, 8, 32, 96)
ARMS = ("developmental", "static_evolved", "fixed", "no_inheritance", "random_mutation")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def all_masks():
    return [sum(1 << i for i in c) for n in range(2, BITS) for c in itertools.combinations(range(BITS), n)]


def split_masks(seed):
    masks = all_masks()
    random.Random(seed ^ 0xA51CE).shuffle(masks)
    # Hold out complete parity compositions, not merely new input rows.
    return masks[:20], masks[20:]


def make_examples(mask, count, seed):
    r = random.Random(seed)
    xs = [[r.randrange(2) for _ in range(BITS)] for _ in range(count)]
    ys = [sum(x[i] for i in range(BITS) if mask >> i & 1) & 1 for x in xs]
    return xs, ys


def develop(genome):
    """Interpret genes into a phenotype. No task-specific operation vocabulary."""
    nodes = []
    for gene in genome["genes"]:
        weights = tuple(int(v) for v in gene)
        if len(weights) != BITS or any(v not in (-1, 0, 1) for v in weights):
            raise ValueError("invalid developmental gene")
        if not any(weights):
            raise ValueError("degenerate feature")
        nodes.append(weights)
    if not NODES_MIN <= len(nodes) <= NODES_MAX:
        raise ValueError("developmental node bound")
    alpha = float(genome["plasticity"])
    if not 0.005 <= alpha <= 0.5:
        raise ValueError("plasticity bound")
    return tuple(nodes), alpha


def activate(x, nodes):
    # Fixed low-level substrate: threshold response of each developed node.
    return [1.0 if sum(a * (2 * bit - 1) for a, bit in zip(w, x)) >= 0 else -1.0
            for w in nodes]


def predict(features, readout, bias):
    z = bias + sum(a * b for a, b in zip(features, readout))
    return 1 if z >= 0 else 0, z


def learn_task(nodes, alpha, mask, seed, train_count=TRAIN_EXAMPLES, checkpoints=SHIFT_CHECKPOINTS):
    """Online feedback learning; evaluate at fixed checkpoints on unseen examples."""
    xs, ys = make_examples(mask, train_count, seed)
    ex, ey = make_examples(mask, EVAL_EXAMPLES, seed ^ 0xC0FFEE)
    readout = [0.0] * len(nodes)
    bias = 0.0
    curve = {}
    check = set(checkpoints)
    def evaluate():
        ok = 0
        for x, y in zip(ex, ey):
            p, _ = predict(activate(x, nodes), readout, bias)
            ok += (p == y)
        return ok / len(ey)
    if 0 in check:
        curve["0"] = evaluate()
    for i, (x, y) in enumerate(zip(xs, ys), 1):
        feat = activate(x, nodes)
        p, z = predict(feat, readout, bias)
        # Delta rule is the only within-life plasticity mechanism. The inherited
        # scalar controls its rate; no target rule or task identity is supplied.
        error = float(y) - p
        for j in range(len(readout)):
            readout[j] += alpha * error * feat[j] / max(1, len(readout))
        bias += alpha * error
        if i in check:
            curve[str(i)] = evaluate()
    return curve


def evaluate_lifetime(genome, masks, seed):
    nodes, alpha = develop(genome)
    rows = []
    for j, mask in enumerate(masks):
        rows.append(learn_task(nodes, alpha, mask, seed + 7919 * j))
    # Acquisition is area under the post-shift learning curve, not genome size.
    points = [statistics.mean(row[str(k)] for row in rows) for k in SHIFT_CHECKPOINTS]
    return {"curve": points, "fitness": sum(points) / len(points),
            "final": points[-1], "initial": points[0]}


def random_genome(rng, n=None):
    n = n if n is not None else rng.randint(NODES_MIN, 12)
    genes = []
    while len(genes) < n:
        w = tuple(rng.choice((-1, 0, 1)) for _ in range(BITS))
        if any(w) and w not in genes:
            genes.append(w)
    return {"genes": [list(w) for w in genes], "plasticity": rng.uniform(0.03, 0.3)}


def mutate(parent, rng, architecture=True, plasticity=True):
    child = {"genes": [list(g) for g in parent["genes"]], "plasticity": parent["plasticity"]}
    if architecture:
        op = rng.randrange(4)
        if op == 0 and len(child["genes"]) < NODES_MAX:
            while True:
                w = [rng.choice((-1, 0, 1)) for _ in range(BITS)]
                if any(w) and w not in child["genes"]:
                    child["genes"].append(w)
                    break
        elif op == 1 and len(child["genes"]) > NODES_MIN:
            child["genes"].pop(rng.randrange(len(child["genes"])))
        elif op == 2:
            i = rng.randrange(len(child["genes"]))
            j = rng.randrange(BITS)
            child["genes"][i][j] = rng.choice((-1, 0, 1))
            if not any(child["genes"][i]):
                child["genes"][i][j] = 1
        else:
            rng.shuffle(child["genes"])
    if plasticity and rng.random() < 0.65:
        child["plasticity"] = min(0.5, max(0.005,
            child["plasticity"] * math.exp(rng.gauss(0, 0.22))))
    return child


def select_next(pop, scores, rng, evolve=True):
    if not evolve:
        return [random_genome(rng) for _ in pop]
    ranked = sorted(zip(scores, pop), key=lambda x: x[0], reverse=True)
    elites = [g for _, g in ranked[:4]]
    nxt = [dict(genes=[list(x) for x in g["genes"]], plasticity=g["plasticity"]) for g in elites]
    while len(nxt) < len(pop):
        parent = rng.choice(elites)
        nxt.append(mutate(parent, rng))
    return nxt


def run_seed(seed, generations, population):
    rng = random.Random(seed)
    train_masks, heldout_masks = split_masks(seed)
    arms = {}
    for arm in ARMS:
        arng = random.Random(seed + 1000003 * (ARMS.index(arm) + 1))
        initial = [random_genome(arng) for _ in range(population)]
        if arm == "static_evolved":
            for g in initial:
                g["plasticity"] = 0.12
        if arm == "fixed":
            founder = initial[0]
            pop = [dict(genes=[list(g) for g in founder["genes"]],
                        plasticity=founder["plasticity"]) for _ in range(population)]
        else:
            pop = initial
        history = []
        best_heldout = None
        for gen in range(generations):
            # Fresh task subset every generation, held-out rule masks never used
            # for selection or adaptation.
            order = list(train_masks)
            arng.shuffle(order)
            tasks = [order[(gen * TASKS_PER_LIFE * 3 + j) % len(order)]
                     for j in range(TASKS_PER_LIFE)]
            scored = [evaluate_lifetime(g, tasks, seed * 100000 + gen * 1000 + i)
                      for i, g in enumerate(pop)]
            scores = [x["fitness"] for x in scored]
            # Frozen held-out probe: evaluate only the four training-selected
            # candidates, never use held-out scores for selection. On the final
            # generation, expand the champion to the complete held-out split.
            ranked_idx = sorted(range(len(pop)), key=lambda i: scores[i], reverse=True)[:4]
            probe_masks = heldout_masks if gen == generations - 1 else heldout_masks[:8]
            hold = [evaluate_lifetime(pop[i], probe_masks, seed * 700000 + gen * 100 + i)
                    for i in ranked_idx]
            hold_score = statistics.mean(x["fitness"] for x in hold)
            best_heldout = hold_score
            history.append({
                "generation": gen,
                "train_acquisition": statistics.mean(scores),
                "heldout_acquisition": hold_score,
                "heldout_final": statistics.mean(x["final"] for x in hold),
                "mean_nodes": statistics.mean(len(g["genes"]) for g in pop),
                "mean_plasticity": statistics.mean(g["plasticity"] for g in pop),
                "unique_genomes": len({digest(g) for g in pop}),
                "phenotype_diversity": len({digest(develop(g)[0]) for g in pop}),
            })
            if arm == "fixed":
                # Fixed architecture and fixed plasticity; only lifetime readout adapts.
                continue
            if arm == "static_evolved":
                # Selection may change architecture, but inherited plasticity rate is fixed.
                for g in pop:
                    g["plasticity"] = 0.12
                pop = select_next(pop, scores, arng, evolve=True)
                for g in pop:
                    g["plasticity"] = 0.12
            elif arm == "no_inheritance":
                # Selection is disabled and each generation is freshly initialized.
                pop = [random_genome(arng) for _ in range(population)]
            elif arm == "random_mutation":
                # Selection disabled; mutations continue from randomly sampled parents.
                pop = [mutate(arng.choice(pop), arng) for _ in pop]
            else:
                pop = select_next(pop, scores, arng, evolve=True)
        arms[arm] = {"history": history, "final_population": pop}
    return {
        "seed": seed,
        "train_masks": train_masks,
        "heldout_masks": heldout_masks,
        "arms": {k: {"history": v["history"]} for k, v in arms.items()},
    }


def summarize(runs):
    summary = {}
    for arm in ARMS:
        finals = [r["arms"][arm]["history"][-1] for r in runs]
        starts = [r["arms"][arm]["history"][0] for r in runs]
        summary[arm] = {
            "heldout_acquisition_final_mean": statistics.mean(x["heldout_acquisition"] for x in finals),
            "heldout_acquisition_initial_mean": statistics.mean(x["heldout_acquisition"] for x in starts),
            "heldout_acquisition_gain": statistics.mean(x["heldout_acquisition"] - y["heldout_acquisition"]
                                                         for x, y in zip(finals, starts)),
            "heldout_final_accuracy": statistics.mean(x["heldout_final"] for x in finals),
            "mean_nodes_final": statistics.mean(x["mean_nodes"] for x in finals),
            "mean_plasticity_final": statistics.mean(x["mean_plasticity"] for x in finals),
            "unique_genomes_final": statistics.mean(x["unique_genomes"] for x in finals),
            "phenotype_diversity_final": statistics.mean(x["phenotype_diversity"] for x in finals),
        }
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[2901, 2902, 2903])
    p.add_argument("--generations", type=int, default=GENERATIONS)
    p.add_argument("--population", type=int, default=POPULATION)
    p.add_argument("--out", type=Path, default=Path("fuckit_v029_runs"))
    args = p.parse_args()
    if args.generations < 2 or not 4 <= args.population <= 128:
        p.error("generations >=2 and population 4..128 required")
    start = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "version": "0.29-developmental-assay-0.1",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "status": "RUNNING",
        "config": {"seeds": args.seeds, "generations": args.generations,
                   "population": args.population, "train_examples_per_task": TRAIN_EXAMPLES,
                   "heldout_examples_per_task": EVAL_EXAMPLES, "tasks_per_life": TASKS_PER_LIFE,
                   "shift_checkpoints": SHIFT_CHECKPOINTS, "arms": ARMS},
        "limitations": [
            "synthetic six-bit parity family, not open-ended intelligence",
            "fixed low-level threshold-feature substrate and delta-rule learner",
            "genome evolves feature construction and plasticity rate only",
            "no culture, competition, niche construction or environment coevolution",
            "no GPU; CPU assay is intentionally tiny",
            "held-out rules are compositional variants in same parity family",
        ],
        "runs": [],
    }
    print("v0.29 DEVELOPMENTAL EVOLVABILITY ASSAY", flush=True)
    print("No GPU; synthetic hidden parity rules; held-out compositions never used for selection.", flush=True)
    try:
        for i, seed in enumerate(args.seeds):
            run = run_seed(seed, args.generations, args.population)
            report["runs"].append(run)
            report["summary"] = summarize(report["runs"])
            report["elapsed_seconds"] = time.perf_counter() - start
            tmp = args.out / "report.json.tmp"
            tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
            tmp.replace(args.out / "report.json")
            print(f"seed {seed} complete {i+1}/{len(args.seeds)} elapsed={report['elapsed_seconds']:.1f}s", flush=True)
            for arm, row in report["summary"].items():
                print(f"  {arm:16s} heldout={row['heldout_acquisition_final_mean']:.4f} "
                      f"gain={row['heldout_acquisition_gain']:+.4f} "
                      f"nodes={row['mean_nodes_final']:.2f} diversity={row['phenotype_diversity_final']:.1f}",
                      flush=True)
        report["status"] = "COMPLETE_DIAGNOSTIC_ONLY"
    except Exception as exc:
        report["status"] = "ERROR_OR_INTERRUPT"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - start
        tmp = args.out / "report.json.tmp"
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp.replace(args.out / "report.json")
        print(f"STATUS={report['status']} elapsed={report['elapsed_seconds']:.1f}s", flush=True)
        print(f"REPORT={args.out / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
