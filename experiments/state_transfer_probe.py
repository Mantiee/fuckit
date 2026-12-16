"""CUDA-only test of transferable state operators and exception repair.
Windows: python state_transfer_probe.py
Requires a CUDA-enabled PyTorch. No downloads or CPU fallback.
Synthetic linear systems, not a language model or a claim of novelty.
"""
import argparse
import time
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dim', type=int, default=16)
    p.add_argument('--operators', type=int, default=1024)
    p.add_argument('--changed', type=int, default=8)
    p.add_argument('--seeds', type=int, default=3)
    args = p.parse_args()
    d, k, c = args.dim, args.operators, args.changed
    if not (2 <= d <= 48 and k >= 3 and 0 <= c <= k - 2 and args.seeds >= 1):
        p.error('Require 2 <= dim <= 48, operators >= 3, 0 <= changed <= operators-2, seeds >= 1')
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is required; no CPU fallback.')
    device = torch.device('cuda:0')
    name = torch.cuda.get_device_name(device)
    if '3090' not in name:
        raise SystemExit(f'Expected RTX 3090, found {name}. No experiment run.')
    dtype = torch.float64
    print(f'{name}; torch {torch.__version__}; CUDA {torch.version.cuda}; dtype={dtype}')
    print(f'dim={d} operators={k} changed={c} seeds={args.seeds}')
    I = torch.eye(d, device=device, dtype=dtype)

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=dtype)

    def timed(fn):
        torch.cuda.synchronize()
        t = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        return result, time.perf_counter() - t

    def oracle(bank, ids, x):
        # One observed next-state vector per row; no model weights exposed.
        return torch.bmm(bank[ids], x.unsqueeze(-1)).squeeze(-1)

    def learn_independent(bank, ids):
        ids_rep = ids.repeat_interleave(d)
        x = I.repeat(len(ids), 1)
        y = oracle(bank, ids_rep, x)
        return y.reshape(-1, d, d).transpose(-1, -2).contiguous()

    def learn_mapping(source, target):
        # W y = A W x for each observed anchor transition, solve for W.
        ids = torch.arange(2, device=device).repeat_interleave(d)
        x = I.repeat(2, 1)
        y = oracle(target, ids, x)
        a = source[ids]
        mat = (I[None, :, :, None] * y[:, None, None, :]
               - a[:, :, :, None] * x[:, None, None, :]).reshape(-1, d*d)
        _, s, vh = torch.linalg.svd(mat, full_matrices=False)
        w = vh[-1].reshape(d, d)
        if s[-2] <= 1e-8 * s[0] or s[-1] > 1e-8 * s[0]:
            raise RuntimeError('Anchor system not uniquely identifiable at tolerance.')
        return w, (s[-2] / s[0]).item()

    def transfer(source, w):
        return torch.linalg.solve(w.expand_as(source), source @ w)

    def repair(target, pred, probe):
        # Detect operator-specific discrepancies using one probe per non-anchor.
        ids = torch.arange(2, k, device=device)
        y = oracle(target, ids, probe[ids])
        yhat = oracle(pred, ids, probe[ids])
        err = torch.linalg.vector_norm(y-yhat, dim=1)
        bad = ids[err > 1e-7]
        out = pred.clone()
        if len(bad):
            out[bad] = learn_independent(target, bad)
        return out, len(bad)

    def metrics(target, pred, eval_x):
        # Held-out test transitions, never passed to learner.
        y = torch.einsum('kij,kqj->kqi', target, eval_x)
        yh = torch.einsum('kij,kqj->kqi', pred, eval_x)
        e = torch.linalg.vector_norm(y-yh, dim=-1)
        return (e < 1e-7).double().mean().item(), e.max().item()

    ids = torch.arange(k, device=device)
    for seed in range(args.seeds):
        torch.manual_seed(seed + 20261216)
        # Random, near-identity source dynamics; no operator labels other than IDs.
        source_world = 0.8*I + 0.15*rand(k,d,d)/(d**0.5)
        source = learn_independent(source_world, ids)
        q1, _ = torch.linalg.qr(rand(d,d))
        q2, _ = torch.linalg.qr(rand(d,d))
        q = q1 @ torch.diag(torch.linspace(0.7,1.3,d,device=device,dtype=dtype)) @ q2
        clean = q @ source_world @ torch.linalg.inv(q)
        changed_ids = torch.randperm(k-2, device=device)[:c]+2
        mixed = clean.clone()
        if c:
            mixed[changed_ids] += 0.3*rand(c,d,1) @ rand(c,1,d) / d
        probe = rand(k,d)
        eval_x = rand(k,16,d)
        # Negative control: a changed rule whose residual annihilates its diagnostic probe.
        adversarial = clean.clone()
        idx = 2
        v = rand(d)
        z = probe[idx]
        v = v - z * (v @ z)/(z @ z)
        adversarial[idx] += 0.3 * torch.outer(rand(d), v)/d
        print(f'\nSEED {seed}; common source observations={k*d}')
        for label, target in [('shared',clean), ('mixed',mixed), ('blind_spot',adversarial)]:
            baseline, tb = timed(lambda: learn_independent(target, ids))
            def shared():
                w, gap = learn_mapping(source, target)
                return transfer(source,w), gap
            (pred, gap), ts = timed(shared)
            (fixed, nbad), tr = timed(lambda: repair(target,pred,probe))
            print(f'  {label} anchor_gap={gap:.3e}')
            for method, model, queries, secs in [
                ('independent',baseline,k*d,tb),
                ('shared_unverified',pred,2*d,ts),
                ('shared_plus_repair',fixed,2*d+k-2+nbad*d,ts+tr)]:
                acc, mx = metrics(target,model,eval_x)
                print(f'    {method:20s} target_queries={queries:6d} total_with_source={queries+k*d:6d} '
                      f'accuracy={acc:.6f} max_error={mx:.3e} seconds={secs:.4f}')
            print(f'    detected_exceptions={nbad}')
    print('\nInterpretation: shared is deliberately favorable; mixed tests repair; blind_spot must expose the single-probe failure. Times are local synthetic compute, not sample-acquisition time. No claim about LLM efficiency.')


if __name__ == '__main__':
    main()
