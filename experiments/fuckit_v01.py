"""Fuckit v0.1: GPU-only qualification of developmental genomes and plasticity.

This is deliberately a restricted meta-learning benchmark, NOT a novel AGI
architecture. No LLM teacher, ecological coevolution, or language in this phase.
Run from Windows CMD: python fuckit_v01.py
"""
import argparse
import itertools
import json
import math
import time
from pathlib import Path

import torch

D = 8
H = 48
SUPPORT = 24
QUERY = 32
COST_WEIGHT = 0.04


def gpu_sync():
    torch.cuda.synchronize()


def generator(seed):
    return torch.Generator(device='cuda').manual_seed(seed)


def library():
    # Fixed primitive grammar: conjunction of +/-1 bits (parity features).
    # Genomes choose which primitives become synaptic feature channels at birth.
    masks = [c for k in range(1, 5) for c in itertools.combinations(range(D), k)]
    bits = ((torch.arange(2 ** D, device='cuda')[:, None] >>
             torch.arange(D, device='cuda')[None, :]) & 1).float() * 2 - 1
    table = torch.stack([bits[:, list(c)].prod(dim=1) for c in masks], dim=1)
    degrees = torch.tensor([len(c) for c in masks], device='cuda')
    return table, degrees


def tasks(table, pool, n, seed, ood=False):
    """Independent hidden functions; no task IDs or hidden coefficients exposed."""
    g = generator(seed)
    # No duplicate support/query inputs within an episode.
    inputs = torch.rand(n, 2 ** D, device='cuda', generator=g).argsort(dim=1)
    features = table[inputs[:, :SUPPORT + QUERY]]
    # Same latent ecology across lifetimes, but never disclose its useful features.
    # OOD uses new 5-way compositions of the same primitives, not unseen primitives.
    if ood:
        count = torch.full((n,), 5, device='cuda', dtype=torch.long)
    else:
        count = torch.where(torch.rand(n, device='cuda', generator=g) < .5, 1, 3)
    chosen = pool[torch.rand(n, pool.numel(), device='cuda', generator=g).argsort(dim=1)[:, :5]]
    signs = torch.randint(0, 2, (n, 5), device='cuda', generator=g).float() * 2 - 1
    selected = features.gather(2, chosen[:, None, :].expand(-1, SUPPORT + QUERY, -1))
    selected = selected * signs[:, None, :] * (torch.arange(5, device='cuda')[None, None, :] < count[:, None, None])
    labels = selected.sum(dim=2).sign()
    return features, labels


def random_dna(n, f, g):
    return {
        'genes': torch.randint(f, (n, H), device='cuda', generator=g),
        'size': torch.randint(4, H + 1, (n,), device='cuda', generator=g),
        # Lifetime learning rate, decay and Hebbian/delta mixture.
        'plastic': torch.rand(n, 3, device='cuda', generator=g),
    }


def copy_dna(dna, index):
    return {k: v[index].clone() for k, v in dna.items()}


def reproduce(dna, scores, n, f, g):
    # Rank-based competition; preserve a small elite, mutate offspring.
    elite = scores.topk(max(2, n // 8)).indices
    parents = elite[torch.randint(elite.numel(), (n - elite.numel(),), device='cuda', generator=g)]
    child = copy_dna(dna, parents)
    mask = torch.rand(child['genes'].shape, device='cuda', generator=g) < .08
    replacements = torch.randint(f, child['genes'].shape, device='cuda', generator=g)
    child['genes'] = torch.where(mask, replacements, child['genes'])
    change = torch.randint(-6, 7, child['size'].shape, device='cuda', generator=g)
    child['size'] = (child['size'] + change).clamp(4, H)
    child['plastic'] = (child['plastic'] + .10 * torch.randn(child['plastic'].shape, device='cuda', generator=g)).clamp(0, 1)
    return {k: torch.cat([dna[k][elite], child[k]], dim=0) for k in dna}


def lifetime(dna, data):
    """Birth -> learn one hidden task -> evaluate, without retaining its history.

    All individuals and episodes run in parallel. Inactive channels are masked
    for vectorization; reported active channels are a LOGICAL cost proxy, not
    measured FLOPs or an actual sparse CUDA acceleration.
    """
    x, y = data
    p, width = dna['genes'].shape
    b, t, _ = x.shape
    f = x.index_select(2, dna['genes'].flatten()).reshape(b, t, p, width).permute(2, 0, 1, 3).contiguous()
    active = torch.arange(width, device='cuda')[None, :] < dna['size'][:, None]
    f = f * active[:, None, None, :]
    w = torch.zeros(p, b, width, device='cuda')
    eta = (.05 + 1.95 * dna['plastic'][:, 0])[:, None]
    decay = (1 - .10 * dna['plastic'][:, 1])[:, None, None]
    mix = dna['plastic'][:, 2, None]
    denom = dna['size'][:, None]
    for i in range(SUPPORT):
        z = f[:, :, i, :]
        pred = (w * z).sum(dim=-1).clamp(-4, 4)
        target = y[None, :, i]
        signal = (1 - mix) * (target - pred) + mix * target
        w = (decay * w + (eta * signal / denom)[:, :, None] * z).clamp(-8, 8)
    pred = (w[:, :, None, :] * f[:, :, SUPPORT:, :]).sum(dim=-1)
    labels = y[None, :, SUPPORT:]
    # A zero logit is a 50% guess, rather than a favorable tie break.
    correct = ((pred * labels > 0).float() + .5 * (pred == 0).float()).mean(dim=(1, 2))
    return correct


def fixed_sgd(data, lr, decay):
    x, y = data
    w = torch.zeros_like(x[:, 0, :])
    for i in range(SUPPORT):
        z = x[:, i, :]
        pred = (w * z).sum(dim=1).clamp(-4, 4)
        w = (decay * w + lr * (y[:, i] - pred)[:, None] * z / x.shape[-1]).clamp(-8, 8)
    pred = (w[:, None, :] * x[:, SUPPORT:, :]).sum(dim=-1)
    return (((pred * y[:, SUPPORT:]) > 0).float() + .5 * (pred == 0).float()).mean().item()


def ridge(data, lam):
    x, y = data
    train = x[:, :SUPPORT, :]
    test = x[:, SUPPORT:, :]
    gram = (train @ train.transpose(-1, -2)) / x.shape[-1]
    eye = torch.eye(SUPPORT, device='cuda')[None, :, :]
    alpha = torch.linalg.solve(gram + lam * eye, y[:, :SUPPORT, None])
    pred = ((test @ train.transpose(-1, -2)) / x.shape[-1] @ alpha).squeeze(-1)
    return (((pred * y[:, SUPPORT:]) > 0).float() + .5 * (pred == 0).float()).mean().item()


def measured(fn, repeats=3):
    # Warm up CUDA, synchronize both boundaries, report median.
    fn()
    gpu_sync()
    times = []
    for _ in range(repeats):
        gpu_sync()
        start = time.perf_counter()
        result = fn()
        gpu_sync()
        times.append(time.perf_counter() - start)
    return float(result), sorted(times)[len(times) // 2]


def save(path, result):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2), encoding='utf-8')
    tmp.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--population', type=int, default=128)
    parser.add_argument('--generations', type=int, default=40)
    parser.add_argument('--dev-episodes', type=int, default=48)
    parser.add_argument('--test-episodes', type=int, default=256)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--minutes', type=float, default=30)
    args = parser.parse_args()
    if min(args.population, args.dev_episodes, args.test_episodes, args.generations, args.seeds) <= 0 or args.population < 8 or args.minutes <= 0:
        parser.error('Positive sizes, population >= 8, minutes > 0 required.')
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. No CPU fallback; no experiment was run.')
    name = torch.cuda.get_device_name(0)
    if '3090' not in name:
        raise SystemExit(f'Expected RTX 3090 on cuda:0, found {name}. Set CUDA_VISIBLE_DEVICES if needed.')
    # All numerical tensors use CUDA. Python only orchestrates and reports.
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision('highest')
    print(f'{name}; torch {torch.__version__}; CUDA {torch.version.cuda}', flush=True)
    table, degrees = library()
    nfeatures = table.shape[1]
    output = Path(f'fuckit_v01_{time.strftime("%Y%m%d_%H%M%S")}.json')
    result = {'config': vars(args), 'device': name, 'torch': torch.__version__, 'features': nfeatures,
              'support': SUPPORT, 'query': QUERY, 'cost_weight': COST_WEIGHT, 'runs': [],
              'notes': 'Qualification only. No LLM teacher, no ecological coevolution. Masked search channel count is a logical proxy, not FLOPs. Held-out champion evaluation slices active channels. All timings use precomputed features, not end-to-end perception. Wall-clock cap is checked between rounds; final evaluation may exceed it.'}
    deadline = time.perf_counter() + 60 * args.minutes
    total_start = time.perf_counter()
    for seed in range(args.seeds):
        if time.perf_counter() >= deadline:
            break
        # A hidden, reusable set of 24 primitives (including distractor candidates
        # in the public library). It changes between seeds, but not within a seed.
        pool = torch.randperm(nfeatures, device='cuda', generator=generator(5000 + seed))[:24]
        dev = tasks(table, pool, args.dev_episodes, 1000 + seed)
        test = tasks(table, pool, args.test_episodes, 2000 + seed)
        ood = tasks(table, pool, args.test_episodes, 3000 + seed, ood=True)
        arms = ['random_cost', 'evolution_quality', 'evolution_cost']
        gs = {arm: generator(90000 + seed * 10 + i) for i, arm in enumerate(arms)}
        initial = random_dna(args.population, nfeatures, generator(4000 + seed))
        populations = {arm: {k: v.clone() for k, v in initial.items()} for arm in arms}
        best = {arm: None for arm in arms}
        best_value = {arm: -math.inf for arm in arms}
        compute = dict.fromkeys(arms, 0.0)
        rounds = 0
        for generation in range(args.generations):
            if time.perf_counter() >= deadline:
                break
            for arm in arms:
                gpu_sync()
                t0 = time.perf_counter()
                dna = populations[arm]
                acc = lifetime(dna, dev)
                penalty = 0 if arm == 'evolution_quality' else COST_WEIGHT
                score = acc - penalty * dna['size'].float() / H
                idx = score.argmax()
                val = score[idx].item()
                if val > best_value[arm]:
                    best_value[arm] = val
                    best[arm] = copy_dna(dna, idx.reshape(1))
                if generation + 1 < args.generations:
                    populations[arm] = (random_dna(args.population, nfeatures, gs[arm]) if arm == 'random_cost'
                                        else reproduce(dna, score, args.population, nfeatures, gs[arm]))
                gpu_sync()
                compute[arm] += time.perf_counter() - t0
            rounds += 1
            if rounds == 1 or rounds % 10 == 0:
                print(f'Seed {seed} round {rounds}/{args.generations}: ' +
                      ' | '.join(f'{a} {best_value[a]:.4f}' for a in arms), flush=True)
        if rounds == 0:
            break
        run = {'seed': seed, 'rounds': rounds, 'candidate_evaluations_per_arm': rounds * args.population,
               'dev_lifetimes_per_arm': rounds * args.population * args.dev_episodes, 'arms': {}}
        for arm in arms:
            dna = best[arm]
            dna['genes'] = dna['genes'][:, :dna['size'][0].item()].contiguous()
            id_acc, id_sec = measured(lambda: lifetime(dna, test)[0].item())
            ood_acc, ood_sec = measured(lambda: lifetime(dna, ood)[0].item())
            stats = {'dev_accuracy': lifetime(dna, dev)[0].item(), 'id_accuracy': id_acc, 'ood_accuracy': ood_acc,
                     'active_channels': dna['size'][0].item(), 'search_seconds': compute[arm],
                     'id_batch_seconds': id_sec, 'ood_batch_seconds': ood_sec,
                     'dna': {k: v[0].tolist() for k, v in dna.items()}}
            run['arms'][arm] = stats
        # Strong, hand-designed baselines; hyperparameters selected ONLY on dev.
        for kind, choices, fun in [
            ('full_features_sgd', list(itertools.product([.1, .5, 1., 2.], [1., .98, .90])), fixed_sgd),
            ('full_features_ridge', [(x,) for x in [.001, .01, .1, 1., 10.]], ridge),
        ]:
            gpu_sync()
            t0 = time.perf_counter()
            chosen = max(choices, key=lambda a: fun(dev, *a))
            gpu_sync()
            tuning_sec = time.perf_counter() - t0
            id_acc, id_sec = measured(lambda: fun(test, *chosen))
            ood_acc, ood_sec = measured(lambda: fun(ood, *chosen))
            run['arms'][kind] = {'dev_accuracy': fun(dev, *chosen), 'id_accuracy': id_acc, 'ood_accuracy': ood_acc,
                                 'active_channels': nfeatures, 'search_seconds': tuning_sec,
                                 'id_batch_seconds': id_sec, 'ood_batch_seconds': ood_sec,
                                 'hyperparameters': chosen, 'dev_lifetimes': len(choices) * args.dev_episodes}
        # Cheap conventional alternative: estimate feature utility across dev
        # lifetimes, then tune the number of retained features and SGD rate.
        gpu_sync()
        t0 = time.perf_counter()
        dx, dy = dev
        correlations = (dx[:, :SUPPORT] * dy[:, :SUPPORT, None]).mean(dim=1)
        ranking = correlations.square().mean(dim=0).argsort(descending=True)
        def restrict(data, k):
            return data[0].index_select(2, ranking[:k]), data[1]
        choices = list(itertools.product([8, 16, 24, 32, 48, 96], [.5, 1., 2.], [1., .98]))
        chosen = max(choices, key=lambda a: fixed_sgd(restrict(dev, a[0]), *a[1:]))
        gpu_sync()
        tuning_sec = time.perf_counter() - t0
        id_acc, id_sec = measured(lambda: fixed_sgd(restrict(test, chosen[0]), *chosen[1:]))
        ood_acc, ood_sec = measured(lambda: fixed_sgd(restrict(ood, chosen[0]), *chosen[1:]))
        run['arms']['selected_features_sgd'] = {
            'dev_accuracy': fixed_sgd(restrict(dev, chosen[0]), *chosen[1:]),
            'id_accuracy': id_acc, 'ood_accuracy': ood_acc, 'active_channels': chosen[0],
            'search_seconds': tuning_sec, 'id_batch_seconds': id_sec, 'ood_batch_seconds': ood_sec,
            'hyperparameters': chosen, 'dev_lifetimes': len(choices) * args.dev_episodes,
        }
        result['runs'].append(run)
        result['elapsed_seconds'] = time.perf_counter() - total_start
        save(output, result)
        print(f'\nSeed {seed} held-out results (accuracy fractions; batch seconds):', flush=True)
        for arm, m in run['arms'].items():
            print(f'  {arm:22s} ID={m["id_accuracy"]:.4f} OOD={m["ood_accuracy"]:.4f} '
                  f'channels={m["active_channels"]:3d} search={m["search_seconds"]:.3f}s batch={m["id_batch_seconds"]:.4f}s', flush=True)
    # Strict engineering screen, not proof of significance. OOD is diagnostic:
    # five-way compositions have not appeared in the development tasks.
    passed = len(result['runs']) == args.seeds and all(r['rounds'] == args.generations for r in result['runs'])
    for r in result['runs']:
        a = r['arms']
        e = a['evolution_cost']
        baselines = [a[k] for k in ('full_features_sgd', 'full_features_ridge', 'selected_features_sgd')]
        b = max(m['id_accuracy'] for m in baselines)
        ood_b = max(m['ood_accuracy'] for m in baselines)
        passed &= (e['id_accuracy'] >= b - .01 and e['ood_accuracy'] >= ood_b - .02
                   and e['id_accuracy'] >= a['random_cost']['id_accuracy'] + .01
                   and e['active_channels'] <= nfeatures / 4
                   and e['id_accuracy'] >= a['evolution_quality']['id_accuracy'] - .01
                   and e['active_channels'] <= .8 * a['evolution_quality']['active_channels'])
    result['qualification'] = 'PASS_FOR_FURTHER_INVESTIGATION' if passed else 'NO_GO_OR_INCOMPLETE'
    result['elapsed_seconds'] = time.perf_counter() - total_start
    save(output, result)
    print(f'\n{result["qualification"]}; {len(result["runs"])}/{args.seeds} seeds; {result["elapsed_seconds"]:.1f}s')
    print(f'Report: {output.resolve()}')
    print('No AGI claim. A pass would justify only a follow-up; inspect actual search/compute costs.')


if __name__ == '__main__':
    main()
