"""Bounded temporal-rule transmission trial. Python 3.10+, standard library."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from hashlib import sha256
from itertools import combinations, product
import json
import os
from pathlib import Path
import platform
import random
from statistics import mean
import time

ALPHABET = 6
WINDOWS = (2, 4, 7, 10)
SPAN = 12
PATTERNS = tuple(product(range(ALPHABET), repeat=2)) + tuple(product(range(ALPHABET), repeat=3))
GRAMMAR = tuple((pattern, window) for pattern in PATTERNS for window in WINDOWS)
INDEX = {rule: i for i, rule in enumerate(GRAMMAR)}
FULL = (1 << len(GRAMMAR)) - 1
PAIRS = (1 << (ALPHABET ** 2 * len(WINDOWS))) - 1
WIDTH = (len(GRAMMAR) + 7) // 8
GENS = 8
SEEDS = tuple(range(24001, 24033))
ARMS = ("compiled", "replay", "last_peer", "scratch", "peer_success", "bag", "pair_only", "utility", "oracle")
TARGETS = ("assembly", "grid")


def affordable_workers():
    return min(8, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)


def mask(trace):
    """Compile matched subsequences by endpoints and possible middle events."""
    result = 0
    for start, first in enumerate(trace):
        middle = set()
        for end in range(start + 1, min(len(trace), start + max(WINDOWS) + 1)):
            last = trace[end]
            windows = [window for window in WINDOWS if end - start <= window]
            for window in windows:
                result |= 1 << INDEX[((first, last), window)]
                for event in middle:
                    result |= 1 << INDEX[((first, event, last), window)]
            middle.add(last)
    return result


def matches(trace, rule):
    """Independent oracle: start anywhere, greedily advance until the deadline."""
    pattern, window = rule
    for start, event in enumerate(trace):
        if event != pattern[0]:
            continue
        next_symbol = 1
        for other in trace[start + 1:start + window + 1]:
            if other == pattern[next_symbol]:
                next_symbol += 1
                if next_symbol == len(pattern):
                    return True
    return False


def wire(masks):
    return b"".join(bits.to_bytes(WIDTH, "little") for bits in masks)


def unwire(payload):
    assert len(payload) == 2 * WIDTH
    return tuple(int.from_bytes(payload[i:i + WIDTH], "little") for i in (0, WIDTH))


def update(prior, rows):
    allowed = list(prior)
    for mode, _, failed, signature in rows:
        allowed[mode] &= signature if failed else FULL ^ signature
    return tuple(allowed)


def histogram(trace):
    return tuple(trace.count(event) for event in range(ALPHABET))


def bag_risks(plans, rows, mode):
    train = [(histogram(trace), failed) for group, trace, failed, _ in rows if group == mode]
    risks = []
    for trace, _, _, _ in plans:
        counts = histogram(trace)
        distances = sorted(
            (sum(abs(x - y) for x, y in zip(counts, past)), idx, failed)
            for idx, (past, failed) in enumerate(train)
        )
        nearest = distances[:7]
        risks.append((0.5 + sum(failed / (1 + d) for d, _, failed in nearest))
                     / (1 + sum(1 / (1 + d) for d, _, _ in nearest)))
    return risks


def risk(signature, allowed, prior=FULL):
    allowed = allowed or prior
    return (signature & allowed).bit_count() / allowed.bit_count()


def scenario(rng, family):
    if family == "ring":
        return rng.randrange(11), tuple(rng.randrange(ALPHABET) for _ in range(11))
    if family == "queue":
        return tuple(tuple(rng.randrange(ALPHABET) for _ in range(5 + lane)) for lane in range(3))
    if family == "assembly":
        return tuple(rng.sample(range(ALPHABET), ALPHABET)), rng.randrange(2)
    labels = tuple(rng.randrange(ALPHABET) for _ in range(20))
    blocked = frozenset(rng.sample(range(1, 20), 4))
    return labels, blocked


def simulate(family, world, actions):
    trace = []
    if family == "ring":
        position, labels = world
        for action in actions:
            position = (position + (-2, -1, 1, 2)[action]) % len(labels)
            trace.append(labels[position])
    elif family == "queue":
        cursor = [0, 0, 0]
        for action in actions:
            lane = action % 3
            if action == 3:
                lane = min(range(3), key=cursor.__getitem__)
            while cursor[lane] == len(world[lane]):
                lane = (lane + 1) % 3
            trace.append(world[lane][cursor[lane]])
            cursor[lane] += 1
    elif family == "assembly":
        slots, phase = world
        slots = list(slots)
        for action in actions:
            tool = 1 + (action + phase) % 5
            slots[0], slots[tool] = slots[tool], slots[0]
            trace.append(slots[0])
            phase = (phase + 1 + (action == 3)) % 5
    else:
        labels, blocked = world
        row, col = 0, 0
        for action in actions:
            dr, dc = ((-1, 0), (1, 0), (0, -1), (0, 1))[action]
            new_row, new_col = row + dr, col + dc
            if 0 <= new_row < 4 and 0 <= new_col < 5 and new_row * 5 + new_col not in blocked:
                row, col = new_row, new_col
            trace.append(labels[row * 5 + col])
    return tuple(trace)


def actions(rng):
    return tuple(rng.randrange(4) for _ in range(SPAN))


def acquire(rng, family, rules, count):
    rows = []
    for i in range(count):
        mode = i % 2
        trace = simulate(family, scenario(rng, family), actions(rng))
        rows.append((mode, trace, matches(trace, rules[mode]), mask(trace)))
    return rows


def tasks(rng, family, count=24):
    batch = []
    for i in range(count):
        world = scenario(rng, family)
        plans = []
        for _ in range(6):
            script = actions(rng)
            trace = simulate(family, world, script)
            plans.append((trace, mask(trace), 0.6 + 0.4 * rng.random(), script))
        batch.append((i % 2, world, plans))
    return batch


def outcomes(batch, rules):
    return [[matches(trace, rules[mode]) for trace, _, _, _ in plans]
            for mode, _, plans in batch]


def evaluate(family, batch, truth, rules, arm, allowed, rows=()):
    failures = 0
    total_reward = 0.0
    regret = 0.0
    brier = 0.0
    choices = []
    for (mode, world, plans), expected in zip(batch, truth):
        realised = [-1 if failed else plan[2] for plan, failed in zip(plans, expected)]
        if arm == "oracle":
            risks = list(map(float, expected))
        elif arm == "utility":
            risks = [0.0] * len(plans)
        elif arm == "bag":
            risks = bag_risks(plans, rows, mode)
        else:
            prior = PAIRS if arm == "pair_only" else FULL
            risks = [risk(plan[1], allowed[mode], prior) for plan in plans]
        chosen = max(range(len(plans)), key=lambda i: (1 - risks[i]) * plans[i][2] - risks[i])
        trace, _, value, script = plans[chosen]
        executed = simulate(family, world, script)
        failed = matches(executed, rules[mode])
        assert executed == trace and failed == expected[chosen]
        reward = -1 if failed else value
        failures += failed
        total_reward += reward
        regret += max(realised) - reward
        brier += mean((p - y) ** 2 for p, y in zip(risks, expected))
        choices.append(chosen)
    size = len(batch)
    return {"n": size, "success": size - failures, "reward": total_reward / size,
            "regret": regret / size, "brier": brier / size, "choices": choices}


def distinct_rules(seed):
    rng = random.Random(seed)
    return tuple((tuple(rng.sample(range(ALPHABET), count)), rng.choice(WINDOWS)) for count in (2, 3))


def validate():
    rng = random.Random(24000)
    for _ in range(48):
        trace = tuple(rng.randrange(ALPHABET) for _ in range(SPAN))
        observed = mask(trace)
        assert all(bool(observed & (1 << i)) == matches(trace, rule) for i, rule in enumerate(GRAMMAR))
    assert unwire(wire((FULL, 0))) == (FULL, 0)
    assert matches((0, 1, 4, 2), ((0, 2), 4))
    assert not matches((0, 1, 4, 2), ((0, 2), 2))
    assert not matches((2, 1, 0), ((0, 2), 4))
    assert len(set(GRAMMAR)) == 1008


def run_chain(seed):
    cpu_started = time.process_time()
    start = time.perf_counter()
    rules = distinct_rules(seed)
    altered = tuple((pattern[::-1], window) for pattern, window in rules)
    source_rng = random.Random(seed * 100 + 11)
    generated = {
        family: tasks(random.Random(seed * 100 + 21 + i), family)
        for i, family in enumerate(TARGETS)
    }
    truth = {family: outcomes(batch, rules) for family, batch in generated.items()}
    messages = wire((FULL, FULL))
    all_rows = []
    previous = []
    series = []
    generation_seconds = time.perf_counter() - start
    for generation in range(GENS):
        acquisition_start = time.perf_counter()
        source = ("ring", "queue")[generation % 2]
        own = acquire(source_rng, source, rules, 10)
        pooled = all_rows + own
        acquisition_seconds = time.perf_counter() - acquisition_start
        result = {"source_family": source, "source_failures": sum(row[2] for row in own),
                  "source_trace_log": [[mode, list(trace), failed] for mode, trace, failed, _ in own],
                  "shared_acquisition_s": acquisition_seconds, "arms": {}}
        arm_order = (seed + generation) % len(ARMS)
        for arm in ARMS[arm_order:] + ARMS[:arm_order]:
            started = time.perf_counter()
            allowed = (FULL, FULL)
            payload_bytes = 0
            if arm == "compiled":
                payload_bytes = len(messages) if generation else 0
                allowed = update(unwire(messages), own)
                messages = wire(allowed)
            elif arm == "replay":
                allowed = update(allowed, pooled)
                payload_bytes = len(all_rows) * (SPAN + 2)
            elif arm == "last_peer":
                allowed = update(allowed, previous + own)
                payload_bytes = len(previous) * (SPAN + 2)
            elif arm == "scratch":
                allowed = update(allowed, own)
            elif arm == "peer_success":
                observed = [row for row in all_rows if not row[2]]
                allowed = update(allowed, observed + own)
                payload_bytes = len(observed) * (SPAN + 2)
            elif arm == "pair_only":
                allowed = update((PAIRS, PAIRS), pooled)
                payload_bytes = len(all_rows) * (SPAN + 2)
            elif arm == "bag":
                payload_bytes = len(all_rows) * (SPAN + 2)
            arm_result = {"fit_s": time.perf_counter() - started, "received_bytes": payload_bytes}
            if arm in ("compiled", "replay"):
                arm_result["allowed_hex"] = [hex(bits) for bits in allowed]
            started = time.perf_counter()
            arm_result["eval"] = {
                family: evaluate(family, batch, truth[family], rules, arm, allowed, pooled)
                for family, batch in generated.items()
            }
            arm_result["eval_s"] = time.perf_counter() - started
            result["arms"][arm] = arm_result
        compiled, replay = (result["arms"][name] for name in ("compiled", "replay"))
        assert compiled["allowed_hex"] == replay["allowed_hex"] and compiled["eval"] == replay["eval"]
        assert all(bits & (1 << INDEX[rule]) for bits, rule in zip(unwire(messages), rules))
        series.append(result)
        all_rows = pooled
        previous = own

    adaptation = {}
    for kind, target_rules in (("stable", rules), ("shift", altered)):
        adaptation[kind] = {}
        for i, family in enumerate(TARGETS):
            rng = random.Random(seed * 100 + 41 + i)
            local = acquire(rng, family, target_rules, 24)
            batch = generated[family]
            actual = outcomes(batch, target_rules)
            snapshots = []
            for budget in (0, 4, 12, 24):
                target_only = update((FULL, FULL), local[:budget])
                transferred = update(unwire(messages), local[:budget])
                guarded = tuple(bits or fresh for bits, fresh in zip(transferred, target_only))
                snapshots.append({
                    "budget": budget, "reset_modes": sum(not bits for bits in transferred),
                    "transfer": evaluate(family, batch, actual, target_rules, "compiled", guarded),
                    "target_only": evaluate(family, batch, actual, target_rules, "scratch", target_only),
                })
            adaptation[kind][family] = snapshots
    return {"seed": seed, "oracle_rules": rules, "series": series, "adaptation": adaptation,
            "setup_s": generation_seconds, "wall_s": time.perf_counter() - start,
            "worker_cpu_s": time.process_time() - cpu_started}


def score(chain, generation, arm, family=None, metric="success"):
    evaluation = chain["series"][generation]["arms"][arm]["eval"]
    selected = (family,) if family else TARGETS
    return mean(evaluation[f][metric] / evaluation[f]["n"] if metric == "success"
                else evaluation[f][metric] for f in selected)


def contrast(values):
    rng = random.Random(24099)
    size = len(values)
    boot = sorted(mean(rng.choices(values, k=size)) for _ in range(10000))
    return {"mean": mean(values), "ci95": [boot[249], boot[9749]],
            "positive_chains": sum(value > 0 for value in values)}


def summarize(chains):
    curves = {}
    checkpoints = {}
    for arm in ("oracle", *ARMS[:-1]):
        curves[arm] = []
        for g in range(GENS):
            rows = [chain["series"][g]["arms"][arm] for chain in chains]
            curves[arm].append({
                "success": mean(score(chain, g, arm) for chain in chains),
                "success_by_family": {family: mean(score(c, g, arm, family) for c in chains) for family in TARGETS},
                "regret": mean(score(chain, g, arm, metric="regret") for chain in chains),
                "reward": mean(score(chain, g, arm, metric="reward") for chain in chains),
                "brier": mean(score(chain, g, arm, metric="brier") for chain in chains),
                "fit_s": sum(row["fit_s"] for row in rows),
                "eval_s": sum(row["eval_s"] for row in rows),
                "received_bytes": sum(row["received_bytes"] for row in rows),
            })
        for g, row in enumerate(curves[arm]):
            if row["success"] >= 0.95 * curves["oracle"][g]["success"] and row["regret"] <= 0.03:
                checkpoints[arm] = g + 1
                break
        checkpoints.setdefault(arm, None)
    pairs = [(f"g8_vs_{arm}", -1, arm) for arm in ("last_peer", "peer_success", "bag")]
    pairs.append(("g8_vs_g1", 0, "compiled"))
    effects = {
        label: {
            scope: contrast([score(c, -1, "compiled", family) - score(c, g, arm, family) for c in chains])
            for scope, family in (("joint", None), *((family, family) for family in TARGETS))
        } for label, g, arm in pairs
    }
    headroom = {family: curves["oracle"][-1]["success_by_family"][family]
                       - curves["utility"][-1]["success_by_family"][family] for family in TARGETS}
    sufficient = all(value >= 0.05 for value in headroom.values())
    passed = sufficient and all(e["joint"]["mean"] >= 0.02 and e["joint"]["ci95"][0] > 0 for e in effects.values())
    return {"curves": curves, "effects": effects, "headroom": headroom,
            "headroom_pass": sufficient, "mechanism_pass": passed,
            "first_equal_quality_generation": checkpoints, "scale": "NO_GO_EXACT_CLASSICAL_EQUIVALENCE"}


def telemetry():
    try:
        import psutil
    except ImportError:
        return "CPU/RAM n/a (optional psutil absent)"
    return f"CPU={psutil.cpu_percent():.0f}% RAM={psutil.virtual_memory().percent:.0f}%"


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=affordable_workers())
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("v024_report.json"))
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("--workers requires 1–8")
    started = time.perf_counter()
    print(f"v0.24  self-test  CPU experiment  workers={args.workers}", flush=True)
    validate()
    if args.self_test:
        print(f"SELF_TEST PASS  elapsed={time.perf_counter() - started:.2f}s", flush=True)
        return
    print(f"SELF_TEST PASS  starting {len(SEEDS)} chains", flush=True)
    chains = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(run_chain, seed) for seed in SEEDS}
        while pending:
            done, pending = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
            chains.extend(job.result() for job in done)
            elapsed = time.perf_counter() - started
            rate = len(chains) / elapsed
            eta = f"{len(pending) / rate:.1f}s" if rate else "calculating"
            print(f"chains={len(chains)}/{len(SEEDS)} elapsed={elapsed:.1f}s ETA={eta} "
                  f"rate={rate:.2f} chains/s {telemetry()}", flush=True)
    chains.sort(key=lambda result: result["seed"])
    report = {"python": platform.python_version(), "system": platform.system(), "workers": args.workers,
              "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "worker_cpu_s": sum(chain["worker_cpu_s"] for chain in chains),
              "chains": chains, "summary": summarize(chains)}
    report["wall_before_write_s"] = time.perf_counter() - started
    save(args.output, report)
    print(f"elapsed_with_write={time.perf_counter() - started:.3f}s  output={args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
