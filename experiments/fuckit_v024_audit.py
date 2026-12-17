"""Exploratory equal-row-count audit using archived v0.24 source trials."""
import argparse
import json
from pathlib import Path
import random
from statistics import mean
import time

from fuckit_v024 import FULL, TARGETS, contrast, evaluate, mask, outcomes, save, tasks, update


def audit(chain):
    seed = chain["seed"]
    rules = [(tuple(pattern), window) for pattern, window in chain["oracle_rules"]]
    history = [
        [(mode, tuple(trace), failed, mask(trace)) for mode, trace, failed in stage["source_trace_log"]]
        for stage in chain["series"]
    ]
    own = history[-1]
    blocks = [[row for row in stage if row[0] == mode] for stage in history[:-1] for mode in (0, 1)]
    successful = [row for block in blocks for row in block if not row[2]]

    positive_model = update((FULL, FULL), successful + own)
    models = []
    rng = random.Random(seed * 100 + 51)
    for _ in range(16):
        mixed = []
        for block in blocks:
            budget = sum(not row[2] for row in block)
            mixed.extend(rng.sample(block, budget))
        assert len(mixed) == len(successful)
        models.append((update((FULL, FULL), mixed + own), sum(row[2] for row in mixed)))
    result = {"seed": seed, "received_rows": len(successful),
              "mean_peer_failures": mean(failures for _, failures in models), "families": {}}
    for index, family in enumerate(TARGETS):
        batch = tasks(random.Random(seed * 100 + 21 + index), family)
        truth = outcomes(batch, rules)
        positive = evaluate(family, batch, truth, rules, "peer_success", positive_model)
        archived_positive = chain["series"][-1]["arms"]["peer_success"]["eval"][family]
        assert positive == archived_positive
        trials = [evaluate(family, batch, truth, rules, "compiled", allowed) for allowed, _ in models]
        result["families"][family] = {
            "success_only": positive["success"], "mixed": [trial["success"] for trial in trials],
            "n": positive["n"],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    chains = [audit(chain) for chain in report["chains"]]

    def difference(chain, family):
        row = chain["families"][family]
        return (mean(row["mixed"]) - row["success_only"]) / row["n"]

    effects = {family: contrast([difference(chain, family) for chain in chains]) for family in TARGETS}
    effects["joint"] = contrast([mean(difference(chain, family) for family in TARGETS) for chain in chains])
    save(args.output, {"effects": effects, "chains": chains, "wall_before_write_s": time.perf_counter() - started})
    print(json.dumps(effects))
    print(f"chains={len(chains)}  elapsed={time.perf_counter() - started:.2f}s  output={args.output.resolve()}")


if __name__ == "__main__":
    main()
