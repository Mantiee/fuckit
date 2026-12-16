"""Fuckit v0.2: CUDA-only gate for evolution of executable learning rules.
Not an AGI benchmark or a novel neuroevolution claim. The readout is fixed;
only the register program updating weights and a persistent trace evolves.
A deterministic simulator supplies labels (not an LLM teacher).
Run: python fuckit_v02.py
"""
import argparse
import json
import time
from pathlib import Path

import torch

D, STEPS, QUERY, OPS, LENGTH = 12, 32, 24, 8, 4
N_INPUT = 10
OP_NAMES = ('add', 'sub', 'mul', 'safe_div', 'max', 'abs', 'tanh', 'neg')
REG_NAMES = ('zero', 'one', 'x', 'y', 'error', 'weight', 'trace', 'norm2', 'c1', 'c2')
DEVICE = 'cuda'


def rng(seed):
    return torch.Generator(device=DEVICE).manual_seed(seed)


def sync():
    torch.cuda.synchronize()


def tasks(seed, n, ood=False):
    """Hidden, changing linear rules. No hidden rule or change flag is exposed."""
    g = rng(seed)
    t = STEPS + QUERY
    x = torch.randn(n, t, D, device=DEVICE, generator=g) / D**.5
    # Some dimensions are correlated. OOD changes correlation and drift/noise.
    mix = .55 if ood else .25
    x = x + mix * x.roll(1, dims=-1)
    w1 = torch.randn(n, D, device=DEVICE, generator=g)
    w2 = torch.randn(n, D, device=DEVICE, generator=g)
    # Randomly timed changes; the learner only sees (x,y) feedback.
    change = torch.randint(10 if ood else 14, 25 if ood else 30, (n,), device=DEVICE, generator=g)
    drift = torch.rand(n, device=DEVICE, generator=g) < (.85 if ood else .5)
    change = torch.where(drift, change, torch.full_like(change, t + 1))
    theta = torch.where((torch.arange(t, device=DEVICE)[None, :] >= change[:, None])[:, :, None],
                        w2[:, None], w1[:, None])
    clean = (x * theta).sum(-1)
    labels = clean + (.12 if ood else .06) * torch.randn(n, t, device=DEVICE, generator=g)
    # Sparse support-label outliers. Query score uses the noise-free target.
    corrupt = torch.rand(n, STEPS, device=DEVICE, generator=g) < (.10 if ood else .04)
    labels[:, :STEPS] += corrupt * torch.randn(n, STEPS, device=DEVICE, generator=g) * 2
    return x, labels, clean


def fresh(n, g, anchors=True):
    # [candidate, instruction, opcode, source A, source B]
    code = torch.randint(OPS, (n, LENGTH, 3), device=DEVICE, generator=g)
    for i in range(LENGTH):
        code[:, i, 1:] = torch.randint(N_INPUT+i, (n, 2), device=DEVICE, generator=g)
    out = torch.randint(N_INPUT+LENGTH, (n, 2), device=DEVICE, generator=g)
    const = torch.rand(n, 2, device=DEVICE, generator=g) * 2 - 1
    if anchors and n >= 2:
        # Same known SGD/NLMS starting programs for both search strategies.
        code[:2].zero_()
        code[:2, 0] = torch.tensor([2, 2, 4], device=DEVICE)
        code[0, 1] = torch.tensor([2, 10, 8], device=DEVICE)
        code[1, 1] = torch.tensor([0, 7, 9], device=DEVICE)
        code[1, 2] = torch.tensor([3, 10, 11], device=DEVICE)
        code[1, 3] = torch.tensor([2, 12, 8], device=DEVICE)
        out[0] = torch.tensor([11, 0], device=DEVICE)
        out[1] = torch.tensor([13, 0], device=DEVICE)
        const[:2] = torch.tensor([[.1,.1],[.5,.1]], device=DEVICE)
    return code, out, const


def take(dna, idx):
    return tuple(a[idx].clone() for a in dna)


def join(a, b):
    return tuple(torch.cat([x,y], dim=0) for x,y in zip(a,b))


def mutate(dna, g):
    c,o,k = (a.clone() for a in dna)
    n = len(c)
    alt = fresh(n, g, anchors=False)
    c = torch.where(torch.rand(c.shape, device=DEVICE, generator=g) < .10, alt[0], c)
    o = torch.where(torch.rand(o.shape, device=DEVICE, generator=g) < .12, alt[1], o)
    k = (k + (torch.rand(k.shape, device=DEVICE, generator=g) < .5) *
         .20 * torch.randn(k.shape, device=DEVICE, generator=g)).clamp(-2,2)
    return c,o,k


def execute(dna, x, y, error, w, trace, norm):
    c,o,k = dna
    p,b,d = w.shape
    z = torch.zeros_like(w)
    regs = [z, z+1, x.expand_as(w), y.expand_as(w), error.expand_as(w), w, trace,
            norm.expand_as(w), k[:,0,None,None].expand_as(w), k[:,1,None,None].expand_as(w)]
    rows = torch.arange(p, device=DEVICE)
    for i in range(LENGTH):
        stack = torch.stack(regs, dim=1)
        a = stack[rows, c[:,i,1]]
        v = stack[rows, c[:,i,2]]
        op = c[:,i,0,None,None]
        # Protected division; all alternatives evaluated for vectorization.
        den = torch.where(v >= 0, v.clamp_min(.05), v.clamp_max(-.05))
        r = torch.where(op == 0, a+v, a-v)
        for j, candidate in enumerate((a*v, a/den, torch.maximum(a,v), a.abs(), a.tanh(), -a), 2):
            r = torch.where(op == j, candidate, r)
        regs.append(r.clamp(-20,20))
    stack = torch.stack(regs, dim=1)
    return stack[rows,o[:,0]], stack[rows,o[:,1]]


def evaluate(dna, data):
    x, y, clean = data
    p,b = dna[0].shape[0], x.shape[0]
    w = torch.zeros(p,b,D,device=DEVICE)
    trace = torch.zeros_like(w)
    online = torch.zeros(p,b,device=DEVICE)
    for t in range(STEPS):
        xt = x[None,:,t,:]
        yt = y[None,:,t,None]
        pred = (w*xt).sum(-1, keepdim=True)
        if t >= 4:
            online += (pred.squeeze(-1)-clean[None,:,t]).square()
        delta, trace = execute(dna, xt, yt, yt-pred, w, trace, xt.square().sum(-1,keepdim=True))
        w = (w + delta).clamp(-20,20)
    pred = torch.einsum('pbd,bqd->pbq',w,x[:,STEPS:])
    query = (pred-clean[None,:,STEPS:]).square().mean(-1)
    return online/(STEPS-4), query


def classic(configs, data):
    # Online SGD, normalized LMS, robust NLMS, and forgetting-factor RLS.
    x,y,clean = data
    n,b = len(configs), len(x)
    mode = torch.tensor([c[0] for c in configs], device=DEVICE)[:,None,None]
    rate = torch.tensor([c[1] for c in configs], device=DEVICE)[:,None,None]
    w = torch.zeros(n,b,D,device=DEVICE)
    has_rls = any(c[0] == 3 for c in configs)
    cov = torch.eye(D,device=DEVICE).expand(n,b,D,D).clone()*10 if has_rls else None
    online = torch.zeros(n,b,device=DEVICE)
    for t in range(STEPS):
        xt = x[None,:,t,:].expand(n,-1,-1)
        pred = (w*xt).sum(-1,keepdim=True)
        err = y[None,:,t,None]-pred
        if t >= 4:
            online += (pred.squeeze(-1)-clean[None,:,t]).square()
        if len(configs)==1:
            kind=configs[0][0]
            if kind==0:
                update=rate*xt*err
            elif kind in (1,2):
                update=rate*xt*(err.clamp(-.75,.75) if kind==2 else err)/(.1+xt.square().sum(-1,keepdim=True))
            else:
                px=torch.matmul(cov,xt.unsqueeze(-1)).squeeze(-1)
                gain=px/(rate+(px*xt).sum(-1,keepdim=True)).clamp_min(.01)
                update=gain*err
                cov=(cov-gain.unsqueeze(-1)*px.unsqueeze(-2))/rate.unsqueeze(-1)
        else:
            norm = .1+xt.square().sum(-1,keepdim=True)
            update = torch.where(mode==0, rate*xt*err, rate*xt*err/norm)
            update = torch.where(mode==2, rate*xt*err.clamp(-.75,.75)/norm, update)
            if has_rls:
                px = torch.matmul(cov,xt.unsqueeze(-1)).squeeze(-1)
                gain = px/(rate+(px*xt).sum(-1,keepdim=True)).clamp_min(.01)
                update = torch.where(mode==3,gain*err,update)
                newcov = (cov-gain.unsqueeze(-1)*px.unsqueeze(-2))/rate.clamp_min(.01).unsqueeze(-1)
                cov = torch.where((mode==3).unsqueeze(-1),newcov,cov)
        w = (w+update).clamp(-20,20)
    pred = torch.einsum('pbd,bqd->pbq',w,x[:,STEPS:])
    query = (pred-clean[None,:,STEPS:]).square().mean(-1)
    return online/(STEPS-4),query


def score(res):
    return .5*(res[0].mean(-1)+res[1].mean(-1))


def describe(dna):
    code,out,const = (a[0].tolist() for a in dna)
    names = list(REG_NAMES)
    lines = []
    for i,(op,a,b) in enumerate(code):
        lines.append(f'r{i} = {OP_NAMES[op]}({names[a]}, {names[b]})')
        names.append(f'r{i}')
    return {'instructions':lines,'delta':names[out[0]],'new_trace':names[out[1]],'constants':const}


def search(seed, method, rounds, population, deadline):
    g = rng(seed+123)
    pop = fresh(population,g)
    archive = []
    sync(); start = time.perf_counter()
    for r in range(rounds):
        if time.perf_counter() >= deadline:
            return None
        data = tasks(seed*10000+r,24)
        losses = score(evaluate(pop,data))
        top = losses.topk(8,largest=False).indices
        elite = take(pop,top)
        # Both methods get identical number of candidate evaluations, including elites.
        archive.append(take(elite,torch.arange(2,device=DEVICE)))
        if r==0 or (r+1)%10==0 or r+1==rounds:
            print(f'  {method:9s} {r+1:3d}/{rounds}: best dev loss {losses[top[0]].item():.5f}',flush=True)
        if method=='evolution':
            parents = take(elite,torch.randint(8,(population-8,),device=DEVICE,generator=g))
            pop = join(elite,mutate(parents,g))
        else:
            pop = join(elite,fresh(population-8,g,anchors=False))
    # Independent validation, not final test. Same shortlist budget for both methods.
    val = tasks(seed*10000+8000,64)
    all_dna = tuple(torch.cat([a[j] for a in archive],dim=0) for j in range(3))
    idx = score(evaluate(all_dna,val)).argmin().reshape(1)
    best = take(all_dna,idx)
    sync(); seconds = time.perf_counter()-start
    return best,seconds


def measured(fn,data):
    # Warm up one identical execution; synchronized time for actual computation.
    fn(data); sync()
    timings=[]
    for _ in range(3):
        start=time.perf_counter(); result=fn(data); sync(); timings.append(time.perf_counter()-start)
    return {'online_mse':result[0].mean().item(),'query_mse':result[1].mean().item(),
            'batch_seconds':sorted(timings)[1]}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rounds',type=int,default=30)
    ap.add_argument('--population',type=int,default=128)
    ap.add_argument('--seeds',type=int,default=3)
    ap.add_argument('--minutes',type=float,default=30)
    a=ap.parse_args()
    if a.rounds<1 or a.population<16 or a.seeds<1 or a.minutes<=0:
        ap.error('Use rounds >= 1, population >= 16, seeds >= 1, minutes > 0.')
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is required; no CPU fallback.')
    if '3090' not in torch.cuda.get_device_name(0):
        raise SystemExit('CUDA device 0 is not an RTX 3090; no experiment was started.')
    print(f'{torch.cuda.get_device_name(0)}; torch {torch.__version__}; CUDA {torch.version.cuda}',flush=True)
    begin=time.perf_counter(); deadline=begin+a.minutes*60
    results=[]
    configs=[(m,r) for m in range(3) for r in (.025,.05,.1,.2,.4,.7,1.)]+[(3,r) for r in (.7,.8,.9,.95,.98,1.)]
    names=('sgd','nlms','robust_nlms','rls')
    with torch.inference_mode():
        for s in range(a.seeds):
            print(f'\nSeed {s}',flush=True)
            row={}; val=tasks(s*10000+8000,64)
            sync(); start=time.perf_counter(); baseline_scores=score(classic(configs,val)); sync()
            baseline_seconds=time.perf_counter()-start
            # Pick best hyperparameter separately for each baseline on validation.
            best_configs={}
            for m,name in enumerate(names):
                choices=[i for i,c in enumerate(configs) if c[0]==m]
                idx=choices[baseline_scores[choices].argmin().item()]
                best_configs[name]=configs[idx]
            for method in ('random','evolution'):
                found=search(s,method,a.rounds,a.population,deadline)
                if found is None:
                    print('Time budget reached (checked between generations).',flush=True)
                    break
                dna,seconds=found
                row[method]={'search_seconds':seconds,'program':describe(dna)}
                for name,offset,ood in [('ID',9000,False),('OOD',9001,True)]:
                    row[method][name]=measured(lambda d:evaluate(dna,d),tasks(s*10000+offset,128,ood))
            if 'evolution' not in row:
                break
            for name,c in best_configs.items():
                row[name]={'config':c,'shared_baseline_tuning_seconds':baseline_seconds}
                for group,offset,ood in [('ID',9000,False),('OOD',9001,True)]:
                    row[name][group]=measured(lambda d:classic([c],d),tasks(s*10000+offset,128,ood))
            results.append(row)
            for name,v in row.items():
                print(f'  {name:12s} ID={v["ID"]["query_mse"]:.5f} OOD={v["OOD"]["query_mse"]:.5f} '
                      f'OOD_online={v["OOD"]["online_mse"]:.5f} OOD_batch={v["OOD"]["batch_seconds"]:.4f}s '
                      f'search={v.get("search_seconds",v.get("shared_baseline_tuning_seconds")):.3f}s',flush=True)
            print('  Evolved program:',json.dumps(row['evolution']['program']),flush=True)
            if time.perf_counter()>=deadline:
                break
    # Predeclared quality gate: 10% lower OOD combined MSE than all controls
    # and no ID regression, on every seed. Timing is separately reported because
    # the interpreter deliberately evaluates inactive instructions. A quality
    # pass justifies compiling the winning program for a fair cost comparison.
    def combined(r,kind,group):
        return .5*(r[kind][group]['query_mse']+r[kind][group]['online_mse'])
    passed=len(results)==a.seeds and all(
        combined(r,'evolution','OOD') <= .9*min(combined(r,k,'OOD') for k in r if k!='evolution')
        and combined(r,'evolution','ID') <= min(combined(r,k,'ID') for k in r if k!='evolution')
        for r in results)
    verdict='QUALITY_GO_FOR_COMPILED_COST_TEST' if passed else 'NO_GO_OR_INCOMPLETE'
    report={'verdict':verdict,'config':vars(a),'elapsed_seconds':time.perf_counter()-begin,'seeds':results,
            'limitations':['Fixed linear readout; only the update program evolves.',
                           'No LLM teacher or cultural coevolution.',
                           'No claim of novelty or AGI. GPU interpreter evaluates unused operations.',
                           'Actual search and execution time reported separately.']}
    path=Path.cwd()/f'fuckit_v02_{time.strftime("%Y%m%d_%H%M%S")}.json'
    path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'\n{verdict}; {len(results)}/{a.seeds} seeds; {report["elapsed_seconds"]:.1f}s\nReport: {path}',flush=True)


if __name__=='__main__':
    main()
