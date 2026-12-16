"""v0.7: transfer of outcome evidence across lifetimes (diagnostic, not AGI).
Native Windows CUDA. No teacher, evolution, RL exploration or online test updates.
"""
import argparse
import json
import math
import os
import subprocess
import threading
import time
from pathlib import Path

import torch
import torch.nn.functional as F

D, A, K = 12, 6, 4
ARMS = ('scratch', 'success', 'mixed', 'censored', 'unrelated')
KERNELS = ('linear', 'poly', 'rbf')


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def rng(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def randn(shape, g, device):
    return torch.randn(shape, generator=g, device=device)


def rand(shape, g, device):
    return torch.rand(shape, generator=g, device=device)


def randint(high, shape, g, device):
    return torch.randint(high, shape, generator=g, device=device)


def gather(x, idx):
    return x.gather(1, idx.reshape(*idx.shape, *([1] * (x.ndim - 2))).expand(*idx.shape, *x.shape[2:]))


def world(families, g, device):
    # Latent nonlinear outcome mechanisms. Parameters are never passed to a learner.
    return (randn((families, D, 20), g, device) / math.sqrt(D),
            randn((families, A, 20), g, device) * 0.6,
            randn((families, 20, K), g, device) * (2.5 / math.sqrt(20)))


def oracle(w, x):
    u, a, v = w
    h = torch.tanh((x @ u).unsqueeze(2) + a.unsqueeze(1))
    return (h @ v.unsqueeze(1)).softmax(-1)


def contexts(n, families, shift, g, device):
    x = randn((families, n, D), g, device)
    x[..., :3] += shift
    return x


def logs(w, n, shift, goal_offset, g, device):
    f = w[0].shape[0]
    x = contexts(n, f, shift, g, device)
    a = randint(A, (f, n), g, device)
    goal = randint(2, (f, n), g, device) + goal_offset
    p = oracle(w, x).gather(2, a[..., None, None].expand(f, n, 1, K)).squeeze(2)
    y = (rand((f, n, 1), g, device) > p.cumsum(-1)).sum(-1).clamp_max(K-1)
    return dict(x=x, a=a, goal=goal, y=y, known=torch.ones_like(y, dtype=torch.bool))


def cat(*rows):
    return {k: torch.cat([r[k] for r in rows], 1) for k in rows[0]}


def select(rows, idx):
    return {k: gather(v, idx) for k, v in rows.items()}


def histories(source, own, n, g, device):
    success = source['y'] == source['goal']
    if int(success.sum(1).min()) < n:
        raise RuntimeError('Insufficient successful records; do not silently drop families')
    priority = rand(success.shape, g, device)
    matched = select(source, priority.topk(n, dim=1).indices)
    successes = select(source, priority.masked_fill(~success, -1).topk(n, dim=1).indices)
    censored = dict(matched)
    censored['known'] = matched['y'] == matched['goal']
    # Remove the true label entirely from censored failures, not just mask its loss.
    censored['y'] = torch.where(censored['known'], matched['y'], -1)
    unrelated = {k: v.roll(1, 0) for k, v in matched.items()}
    return dict(scratch=own, success=cat(successes, own), mixed=cat(matched, own),
                censored=cat(censored, own), unrelated=cat(unrelated, own)), matched


def inputs(x, a):
    return torch.cat((x, F.one_hot(a, A).to(x.dtype)), -1)


class Brain(torch.nn.Module):
    """Independent per-family MLPs, trained simultaneously by batched GEMM."""
    def __init__(self, f, g, device, width=48):
        super().__init__()
        self.w1 = torch.nn.Parameter(randn((f, D+A, width), g, device) / math.sqrt(D+A))
        self.b1 = torch.nn.Parameter(torch.zeros((f, 1, width), device=device))
        self.w2 = torch.nn.Parameter(randn((f, width, K), g, device) / math.sqrt(width))
        self.b2 = torch.nn.Parameter(torch.zeros((f, 1, K), device=device))

    def forward(self, z):
        return torch.tanh(z @ self.w1 + self.b1) @ self.w2 + self.b2


def loss_fn(logits, rows):
    lp = logits.log_softmax(-1)
    # Complete labels: categorical CE. Censored failures: marginal likelihood Y != goal.
    y = rows['y'].clamp_min(0)
    full = -lp.gather(-1, y[..., None]).squeeze(-1)
    allowed = ~F.one_hot(rows['goal'], K).bool()
    partial = -lp.masked_fill(~allowed, -torch.inf).logsumexp(-1)
    return torch.where(rows['known'], full, partial).mean()


def mlp_fit(rows, seed, device, steps, monitor):
    model = Brain(rows['x'].shape[0], rng(device, seed), device)
    opt = torch.optim.Adam(model.parameters(), lr=0.015)
    z = inputs(rows['x'], rows['a'])
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(z), rows)
        loss.backward()
        opt.step()
        monitor.inner = (i+1, steps, rows['a'].numel())
    return model, float(loss.detach())


def kernel(x, a, xx, aa, kind):
    dot = (x @ xx.transpose(1, 2)) / D
    same = (a.unsqueeze(-1) == aa.unsqueeze(1)).to(x.dtype)
    if kind == 'linear':
        base = 1 + dot
    elif kind == 'poly':
        base = (1 + dot).square()
    elif kind == 'rbf':
        dist = (x.square().sum(-1, keepdim=True) + xx.square().sum(-1).unsqueeze(1)) / D - 2*dot
        base = (-dist.clamp_min(0)/2).exp()
    else:
        raise ValueError(kind)
    return base * (0.25 + 0.75 * same)


def krr_fit(rows, kind, reg):
    if not bool(rows['known'].all()):
        raise ValueError('KRR requires full observed outcomes')
    x, a = rows['x'], rows['a']
    gram = kernel(x, a, x, a, kind)
    gram = (gram + gram.transpose(1, 2)) * 0.5
    gram.diagonal(dim1=1, dim2=2).add_(reg)
    y = F.one_hot(rows['y'], K).to(x.dtype) - 1/K
    coeff = torch.linalg.solve(gram, y)
    return x, a, coeff, kind


def choices(x, goals, predictor):
    f, n, d = x.shape
    xx = x.unsqueeze(2).expand(f, n, A, d).reshape(f, n*A, d)
    aa = torch.arange(A, device=x.device).view(1, 1, A).expand(f, n, A).reshape(f, n*A)
    out = predictor(xx, aa).reshape(f, n, A, K)
    return out.gather(-1, goals[:, :, None, None].expand(f, n, A, 1)).squeeze(-1).argmax(-1)


@torch.no_grad()
def score(w, x, goal, predictor):
    action = choices(x, goal, predictor)
    true_p = oracle(w, x).gather(-1, goal[:, :, None, None].expand(*goal.shape, A, 1)).squeeze(-1)
    value = true_p.gather(-1, action[..., None]).squeeze(-1)
    return dict(value=float(value.mean()), random=float(true_p.mean()), oracle=float(true_p.max(-1).values.mean()),
                per_family=value.mean(1).tolist())


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


class Monitor:
    def __init__(self, total, device):
        self.start = time.perf_counter(); self.total = total; self.done = 0; self.phase = 'initialization'
        self.device = device; self.stop = threading.Event()
        self.inner = None; self.stage_start = self.start
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        try:
            import psutil
        except ImportError:
            psutil = None
        while not self.stop.is_set():
            t = time.perf_counter()-self.start
            eta = f'{t*(self.total-self.done)/self.done:.1f}s (stage-count estimate)' if self.done else 'unknown'
            cpu = f'CPU {psutil.cpu_percent()}% RAM {psutil.virtual_memory().percent}%' if psutil else 'CPU/RAM unavailable'
            gpu = 'CPU smoke'
            if self.device.type == 'cuda':
                try:
                    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw','--format=csv,noheader,nounits'], text=True, timeout=2).strip()
                except Exception:
                    gpu = 'unavailable'
            detail = ''
            if self.inner:
                i, steps, records = self.inner
                dt = max(0.001, time.perf_counter()-self.stage_start)
                detail = f' | update {i}/{steps} {i*records/dt:.0f} queued record-passes/s'
            print(f'[{self.phase}] {self.done}/{self.total} | elapsed {t:.1f}s ETA {eta} | {cpu} | GPU %/MiB/totalMiB/C/W {gpu}{detail}', flush=True)
            self.stop.wait(5)

    def close(self):
        self.stop.set(); self.thread.join(timeout=3)


def smoke(device):
    g = rng(device, 7); w = world(4, g, device)
    src = logs(w, 256, -0.5, 0, g, device); own = logs(w, 24, 0.5, 2, g, device)
    h, m = histories(src, own, 12, g, device)
    assert (h['success']['y'][:, :12] == h['success']['goal'][:, :12]).all()
    for k in ('x','a','goal'):
        assert torch.equal(h['mixed'][k], h['censored'][k])
    assert torch.equal(h['mixed']['y'][h['censored']['known']], h['censored']['y'][h['censored']['known']])
    assert (h['censored']['y'][~h['censored']['known']] == -1).all()
    assert (~h['censored']['known']).any()
    for rows in h.values():
        for k in own:
            assert torch.equal(rows[k][:, -24:], own[k])
    xx = contexts(16, 4, 1, g, device); goals = randint(2, (4,16), g, device)+2
    for kind in KERNELS:
        x,a,c,k = krr_fit(h['mixed'], kind, 0.3)
        r = score(w,xx,goals,lambda z,b: kernel(z,b,x,a,k)@c)
        assert 0 <= r['value'] <= r['oracle']+1e-6 <= 1+1e-6
    b = Brain(4, rng(device,8), device)
    lp = b(inputs(h['censored']['x'],h['censored']['a']))
    l = loss_fn(lp,h['censored']); l.backward()
    assert torch.isfinite(l) and all(torch.isfinite(p.grad).all() for p in b.parameters())
    # Verify censored objective against explicit sum of non-goal probabilities.
    row = h['censored']; p = lp.detach().softmax(-1); missing = ~row['known']
    want = torch.where(row['known'], p.gather(-1,row['y'].clamp_min(0)[...,None]).squeeze(-1), 1-p.gather(-1,row['goal'][...,None]).squeeze(-1))
    assert torch.allclose(l.detach(), -want.clamp_min(1e-8).log().mean(), atol=1e-6)
    print('SMOKE PASS', device, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cpu-smoke', action='store_true'); p.add_argument('--smoke', action='store_true')
    p.add_argument('--families', type=int, default=32); p.add_argument('--steps', type=int, default=100)
    p.add_argument('--seeds', type=int, nargs='+', default=[701,702,703]); p.add_argument('--max-seconds', type=float, default=600)
    args = p.parse_args()
    if args.families < 2 or args.steps < 1 or len(set(args.seeds)) != len(args.seeds) or not args.seeds or args.max_seconds <= 0:
        p.error('Need >=2 families, positive steps/budget, unique seeds')
    torch.manual_seed(1)
    if args.cpu_smoke:
        torch.set_num_threads(2); smoke(torch.device('cpu')); return
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable; CPU neural training is not allowed')
    device = torch.device('cuda'); print(torch.cuda.get_device_name(0), flush=True)
    n_source, n_own, n_test, n_share = 1024, 64, 256, 96
    # 5 MLP arms and 6 KRR settings x 2 arms; 2 test sets per fit.
    total = len(args.seeds)*(len(ARMS)+len(KERNELS)*2*2)
    mon = Monitor(total, device)
    out = Path('fuckit_v07_runs')/time.strftime('%Y%m%d_%H%M%S'); out.mkdir(parents=True, exist_ok=False)
    report = dict(config=vars(args), gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
                  source_records=n_source, own_records=n_own, transmitted_records=n_share, test_per_shift=n_test,
                  seeds={}, status='running', decision='INCOMPLETE')
    start = time.perf_counter()
    try:
        smoke(device)
        if args.smoke:
            report['status']='smoke_only'; return
        for seed in args.seeds:
            mon.phase = f'{seed} data generation'; sync(device); t = time.perf_counter()
            g = rng(device, seed); w = world(args.families,g,device)
            src = cat(*[logs(w, n_source//4, s, 0, g, device) for s in (-1.0,-0.5,0.0,0.5)])
            sync(device); source_seconds=time.perf_counter()-t
            t=time.perf_counter(); own = logs(w,n_own,0.75,2,g,device); sync(device)
            own_seconds=time.perf_counter()-t
            t=time.perf_counter(); h, matched = histories(src,own,n_share,g,device); sync(device)
            row = dict(source_generation_seconds=source_seconds, own_generation_seconds=own_seconds, selection_seconds=time.perf_counter()-t,
                       transmitted_failure_fraction=float((matched['y']!=matched['goal']).float().mean()), arms={})
            report['seeds'][str(seed)] = row
            tests = {name:(contexts(n_test,args.families,shift,g,device),randint(2,(args.families,n_test),g,device)+2) for name,shift in [('ID',0.75),('OOD',1.75)]}
            specs = [('mlp',arm,None,None) for arm in ARMS] + [('krr',arm,k,r) for arm in ('scratch','mixed') for k in KERNELS for r in (0.1,1.0)]
            for method,arm,k,r in specs:
                if time.perf_counter()-start > args.max_seconds:
                    report['status']='partial_budget'; return
                name = f'{method}_{arm}' if method=='mlp' else f'{method}_{arm}_{k}_{r}'
                mon.phase = f'{seed} {name}'; mon.inner=None; sync(device); t=time.perf_counter(); mon.stage_start=t
                if method=='mlp':
                    model, loss = mlp_fit(h[arm],seed+9000,device,args.steps,mon)
                    predict = lambda x,a: model(inputs(x,a))
                else:
                    xx,aa,coeff,kind=krr_fit(h[arm],k,r); loss=None
                    predict=lambda x,a: kernel(x,a,xx,aa,kind)@coeff
                sync(device); fit=time.perf_counter()-t; mon.inner=None
                t=time.perf_counter(); metrics={key:score(w,*test,predict) for key,test in tests.items()}; sync(device)
                eval_time=time.perf_counter()-t
                records=h[arm]['x'].shape[1]*args.families
                result=dict(fit_seconds=fit,eval_seconds=eval_time,records=records,source_interactions=(n_source*args.families if arm!='scratch' else 0),own_interactions=n_own*args.families,
                            fit_record_passes=records*args.steps if method=='mlp' else None, loss=loss, **metrics)
                row['arms'][name]=result; mon.done+=1
                speed = f' | {records*args.steps/max(fit,1e-9):.0f} record-passes/s' if method=='mlp' else ''
                print(f'{seed} {name}: ID {metrics["ID"]["value"]:.4f} OOD {metrics["OOD"]["value"]:.4f} fit {fit:.3f}s eval {eval_time:.3f}s{speed}',flush=True)
                save(out/'report.json',report)
        # Seed is replication unit. Family metrics also preserved, not treated as independent training seeds.
        controls=['mlp_scratch','mlp_success','mlp_censored','mlp_unrelated']+[f'krr_{a}_{k}_{r}' for a in ('scratch','mixed') for k in KERNELS for r in (0.1,1.0)]
        gate={}
        for split in ('ID','OOD'):
            gate[split]={}
            for c in controls:
                ds=[s['arms']['mlp_mixed'][split]['value']-s['arms'][c][split]['value'] for s in report['seeds'].values()]
                mean=sum(ds)/len(ds)
                gate[split][c]=dict(deltas=ds,mean=mean,passes=all(d>0 for d in ds) and mean>=0.01)
        report['gate']=gate
        report['decision']='REPLICATE_ONLY' if all(x['passes'] for s in gate.values() for x in s.values()) else 'NO_GO_SCALE'
        report['status']='complete'
        print(json.dumps(gate,indent=2),report['decision'],flush=True)
    except BaseException as exc:
        report['status']='error'; report['error']=repr(exc); raise
    finally:
        mon.close(); report['wall_seconds']=time.perf_counter()-start
        save(out/'report.json',report); print('Report:',out/'report.json',flush=True)


if __name__ == '__main__':
    main()
