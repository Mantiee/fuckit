"""Final finite-map audit: exact meet-in-the-middle synthesis on RTX 3090.
Same teacher_gate held-out tasks, no training or teacher at test time.
Full-domain target used ONLY to evaluate a candidate chosen from public examples.
The algorithm exploits the disclosed permutation DSL, not a general intelligence claim.
"""
from pathlib import Path
import argparse
import time
import torch
import fuckit_v04_experiment as e
import fuckit_v04_teacher_gate as t


def extend(maps, prim):
    n, d = maps.shape
    return torch.unique(prim[:, maps].reshape(-1, d), dim=0)


def prepare(prim):
    d = prim.shape[1]
    x = torch.arange(d, device=prim.device)
    assert torch.equal(prim.sort(1).values, x.expand_as(prim)), 'DSL is not bijective'
    assert torch.equal(prim[0], x), 'Identity missing'
    # Identity makes these sets include all shorter compositions.
    left = extend(prim, prim)
    right = extend(left, prim)
    inv = right.argsort(1)
    assert torch.equal(right.gather(1, inv), x.expand_as(right))
    return left, right, inv


def solve(task, left, right, inv, library, prim):
    target, examples, heldout, _, linked = task
    observed = target[examples]
    # Find all compatible prefix/suffix pairs. The first example provides an
    # index-like filter; remaining examples reject incompatible pairs.
    prefix = left[:, examples]
    wanted = inv[:, observed]
    a, b = torch.where(wanted[:, :1] == prefix[:, 0][None, :])
    initial_pairs = len(a)
    if len(a):
        keep = (wanted[a] == prefix[b]).all(1)
        a, b = a[keep], b[keep]
    compatible_pairs = len(a)
    matches = right[a].gather(1, left[b])
    # Optional teacher library: all maps obtainable via <=2 appended primitives.
    # Used only as public prior; no hidden target involved in selecting a map.
    library_count = 0
    if library is not None:
        pool = extend(extend(library, prim), prim)
        library_count = len(pool)
        m = pool[(pool[:, examples] == observed).all(1)]
        # Prefer consistent short programs relative to the public library.
        selected_pool = m if len(m) else matches
        matches = torch.cat((matches, m), dim=0)
    else:
        selected_pool = matches
    unique = torch.unique(matches, dim=0)
    if len(selected_pool):
        # Lexicographic selection, never looking at heldout labels.
        candidate = torch.unique(selected_pool, dim=0)[0]
        accuracy, solved = e.evaluate(candidate, target, heldout)
    else:
        accuracy, solved = 0.0, False
    # Oracle coverage/ambiguity is scored only after selection. Never fed back.
    target_in_pool = bool((unique == target).all(1).any().item()) if len(unique) else False
    return dict(accuracy=accuracy, solved=solved, linked=linked,
                distinct_consistent=len(unique), target_in_pool=target_in_pool,
                initial_pairs=initial_pairs, compatible_pairs=compatible_pairs,
                possible_pairs=len(left)*len(right), library_candidates=library_count,
                public_examples=len(examples))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.seeds <= 10: parser.error('seeds must be 1..10')
    if not torch.cuda.is_available(): raise SystemExit('CUDA required; no CPU fallback')
    dev = torch.device('cuda:0'); name = torch.cuda.get_device_name(dev)
    if 'RTX 3090' not in name: raise SystemExit('Expected RTX 3090, got '+name)
    print(name, torch.__version__, torch.version.cuda, flush=True)
    print('EXACT PERMUTATION DSL AUDIT; no evolution, no training, no hidden-label selection.', flush=True)
    root = Path(__file__).resolve().parent/'fuckit_v04_runs'/time.strftime('%Y%m%d_%H%M%S_exact_baseline')
    root.mkdir(parents=True, exist_ok=False)
    e.sync(); start = time.perf_counter(); prim = e.primitives(dev)
    left, right, inv = prepare(prim); e.sync(); setup = time.perf_counter()-start
    print(f'Prefix maps={len(left)} suffix maps={len(right)} shared setup={setup:.4f}s', flush=True)
    # Positive control tests the join and the inversion path using a known five-step map.
    y = prim[0]
    for i in [3, 5, 9, 12, 15]: y = prim[i][y]
    x = torch.arange(e.D, device=dev)
    control = solve((y,x[:e.K],x[e.K:],0,False),left,right,inv,None,prim)
    assert control['target_in_pool'], 'Exact join failed positive control'
    report = dict(device=name, config=vars(args), shared_setup_seconds=setup, rows=[],
                  limitations=['Known finite permutation DSL; meet-in-the-middle is domain-specific',
                  'Not a candidate-budget-matched comparison: implicit pair counts and measured runtime reported separately',
                  'Same curriculum generator and held-out task seeds as teacher_gate',
                  'Full domain used only for evaluation and semantic deduplication of known candidate functions, never target-based selection',
                  'Teacher library generated from separate development tasks; optional branch does not update it',
                  'No novel intelligence claim'])
    for seed in range(args.seeds):
        e.sync(); tick = time.perf_counter()
        maps, _, _, test = t.make_curriculum(11000+seed,dev,prim)
        e.sync(); teacher_seconds = time.perf_counter()-tick
        for arm in ('exact_private','exact_demo'):
            lib = maps[:8] if arm=='exact_demo' else None
            for family, task in test:
                e.sync(); tick = time.perf_counter()
                r = solve(task,left,right,inv,lib,prim); e.sync()
                r.update(seed=seed,arm=arm,family=family,seconds=time.perf_counter()-tick,teacher_setup_seconds=teacher_seconds)
                report['rows'].append(r)
            rows=[r for r in report['rows'] if r['seed']==seed and r['arm']==arm]
            print(f'Seed {seed} {arm}: solved={sum(r["solved"] for r in rows)}/{len(rows)} '
                  f'unique={sum(r["distinct_consistent"]==1 for r in rows)} '
                  f'coverage={sum(r["target_in_pool"] for r in rows)} '
                  f'seconds={sum(r["seconds"] for r in rows):.4f}', flush=True)
            e.write_json(root/'report.json',report)
    print('\nHELDOUT SUMMARY',flush=True)
    for arm in ('exact_private','exact_demo'):
        for family in ('one_step','two_step','unlinked','all'):
            rows=[r for r in report['rows'] if r['arm']==arm and (family=='all' or r['family']==family)]
            if not rows: continue
            n=len(rows)
            print(f'{arm:14s} {family:10s} solved={sum(r["solved"] for r in rows)}/{n} '
                  f'acc={sum(r["accuracy"] for r in rows)/n:.4f} '
                  f'unique={sum(r["distinct_consistent"]==1 for r in rows)}/{n} '
                  f'coverage={sum(r["target_in_pool"] for r in rows)}/{n} '
                  f'seconds={sum(r["seconds"] for r in rows):.4f}',flush=True)
    report['status']='COMPLETE'; report['seconds']=time.perf_counter()-start
    e.write_json(root/'report.json',report)
    print(f'COMPLETE {report["seconds"]:.3f}s\nReport: {root / "report.json"}',flush=True)

if __name__=='__main__':
    with torch.inference_mode(): main()
