"""v0.7b: matched classical outcome-label ablation; requires v0.7 beside this file."""
import argparse
import math
import time
from pathlib import Path
import torch
import torch.nn.functional as F
import fuckit_v07_transfer as v

SEEDS = (711, 712, 713, 714, 715)
ARMS = ('mixed', 'censored', 'scratch')
METHODS = ('kernel_logistic', 'ridge')
STEPS, REG, LR = 120, 0.01, 0.05


def labels(rows):
    # Uniform imputation is a deliberately simple control, not an unbiased estimator.
    full = F.one_hot(rows['y'].clamp_min(0), v.K).float()
    partial = (1-F.one_hot(rows['goal'], v.K).float())/(v.K-1)
    return torch.where(rows['known'][..., None], full, partial)


def ridge(rows):
    x, a = rows['x'], rows['a']
    gram = v.kernel(x, a, x, a, 'rbf')
    gram = (gram+gram.transpose(1,2))*0.5
    gram.diagonal(dim1=1,dim2=2).add_(1.0)
    L = torch.linalg.cholesky(gram)
    c = torch.cholesky_solve(labels(rows)-1/v.K,L)
    return lambda z,b: v.kernel(z,b,x,a,'rbf')@c


def logistic(rows, steps, monitor=None):
    # Classical regularized multinomial kernel regression in whitened Gram coordinates.
    x, a = rows['x'], rows['a']
    gram = v.kernel(x,a,x,a,'rbf')
    gram = (gram+gram.transpose(1,2))*0.5
    gram.diagonal(dim1=1,dim2=2).add_(1e-4)
    L = torch.linalg.cholesky(gram)
    W = torch.zeros((*a.shape,v.K),device=x.device,requires_grad=True)
    opt = torch.optim.Adam([W],lr=LR)
    def objective():
        return v.loss_fn(L@W,rows)+REG*W.square().sum((1,2)).mean()/2
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = objective(); loss.backward(); opt.step()
        if monitor is not None:
            monitor.inner = (i+1,steps,a.numel())
    final_objective = float(objective().detach())
    if not torch.isfinite(W).all() or not math.isfinite(final_objective):
        raise RuntimeError('Nonfinite kernel logistic fit')
    W = W.detach()
    # With L L^T = Gram, query features are K_query L^-T.
    coeff = torch.linalg.solve_triangular(L.transpose(1,2),W,upper=True)
    def predict(z,b): return (v.kernel(z,b,x,a,'rbf')@coeff).softmax(-1)
    predict.objective=final_objective
    return predict


def fixture(seed, families, device):
    g=v.rng(device,seed); w=v.world(families,g,device)
    src=v.cat(*[v.logs(w,256,s,0,g,device) for s in (-1.,-.5,0.,.5)])
    own=v.logs(w,64,.75,2,g,device)
    h,m=v.histories(src,own,96,g,device)
    tests={n:(v.contexts(256,families,s,g,device),v.randint(2,(families,256),g,device)+2)
           for n,s in [('ID',.75),('OOD',1.75)]}
    return w,h,tests,float((m['y']!=m['goal']).float().mean())


def smoke(device):
    w,h,tests,_=fixture(710,4,device)
    m,c=h['mixed'],h['censored']; known=c['known']
    for key in ('x','a','goal'):
        assert torch.equal(m[key],c[key])
    assert (~known).any() and (c['y'][~known]==-1).all()
    assert torch.equal(c['y'][known],m['y'][known])
    assert torch.allclose(labels(c).sum(-1),torch.ones_like(c['y'],dtype=torch.float32))
    assert (labels(c).gather(-1,c['goal'][...,None]).squeeze(-1)[~known]==0).all()
    z,b=m['x'],m['a']; G=v.kernel(z,b,z,b,'rbf')
    H=(G+G.transpose(1,2))*0.5+torch.eye(G.shape[-1],device=device)
    rhs=labels(m)-1/v.K
    coef=torch.stack([torch.linalg.solve(h,y) for h,y in zip(H,rhs)])
    assert torch.allclose(ridge(m)(z,b),G@coef,atol=1e-5)
    for arm in ARMS:
        for fit in (ridge,lambda r: logistic(r,8)):
            pred=fit(h[arm]); r=v.score(w,*tests['ID'],pred)
            assert 0<=r['value']<=r['oracle']+1e-6
    print('SMOKE PASS',device,flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--cpu-smoke',action='store_true')
    p.add_argument('--smoke',action='store_true'); args=p.parse_args()
    if args.cpu_smoke:
        torch.set_num_threads(2); smoke(torch.device('cpu')); return
    if not torch.cuda.is_available(): raise SystemExit('CUDA required')
    device=torch.device('cuda'); print(torch.cuda.get_device_name(0),flush=True)
    start=time.perf_counter(); mon=v.Monitor(len(SEEDS)*len(ARMS)*len(METHODS),device)
    out=Path('fuckit_v07b_runs')/time.strftime('%Y%m%d_%H%M%S'); out.mkdir(parents=True,exist_ok=False)
    report=dict(status='running',decision='INCOMPLETE',seeds={},config=dict(families=32,steps=STEPS,reg=REG,lr=LR,seeds=SEEDS,source=1024,own=64,transmitted=96,test_per_shift=256),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0))
    try:
        smoke(device)
        if args.smoke: report['status']='smoke_only'; return
        mon.phase='warmup'; t=time.perf_counter(); w,h,tests,_=fixture(710,32,device)
        for method in METHODS:
            pred=logistic(h['mixed'],10) if method=='kernel_logistic' else ridge(h['mixed'])
            v.score(w,*tests['ID'],pred)
        v.sync(device); report['warmup_seconds']=time.perf_counter()-t
        for seed in SEEDS:
            mon.phase=f'{seed} data'; v.sync(device); t=time.perf_counter()
            w,h,tests,failure=fixture(seed,32,device); v.sync(device)
            row=dict(data_seconds=time.perf_counter()-t,transmitted_failure_fraction=failure,arms={}); report['seeds'][str(seed)]=row
            for method in METHODS:
                for arm in (ARMS if seed%2 else tuple(reversed(ARMS))):
                    if time.perf_counter()-start>600: report['status']='partial_budget'; return
                    name=f'{method}_{arm}'; mon.phase=f'{seed} {name}'; mon.inner=None
                    v.sync(device); t=time.perf_counter(); mon.stage_start=t
                    pred=logistic(h[arm],STEPS,mon) if method=='kernel_logistic' else ridge(h[arm])
                    v.sync(device); fit=time.perf_counter()-t; mon.inner=None; t=time.perf_counter()
                    metrics={n:v.score(w,*test,pred) for n,test in tests.items()}; v.sync(device); ev=time.perf_counter()-t
                    row['arms'][name]=dict(fit_seconds=fit,eval_seconds=ev,records=h[arm]['a'].numel(),source_interactions=0 if arm=='scratch' else 32768,own_interactions=2048,objective=getattr(pred,'objective',None),**metrics)
                    mon.done+=1; print(f'{seed} {name}: ID {metrics["ID"]["value"]:.4f} OOD {metrics["OOD"]["value"]:.4f} fit {fit:.4f}s eval {ev:.4f}s',flush=True)
                    v.save(out/'report.json',report)
        gate={}
        for method in METHODS:
            gate[method]={}
            for split in ('ID','OOD'):
                ds=[s['arms'][method+'_mixed'][split]['value']-s['arms'][method+'_censored'][split]['value'] for s in report['seeds'].values()]
                mean=sum(ds)/len(ds); gate[method][split]=dict(deltas=ds,mean=mean,passes=all(d>0 for d in ds) and mean>=.01)
        report['gate']=gate; report['decision']='CLASSICAL_INFORMATION_BENEFIT' if all(x['passes'] for x in gate['kernel_logistic'].values()) else 'INCONCLUSIVE'
        report['status']='complete'; print(gate,report['decision'],flush=True)
    except BaseException as e:
        report['status']='error'; report['error']=repr(e); raise
    finally:
        mon.close(); report['wall_seconds']=time.perf_counter()-start; v.save(out/'report.json',report); print('Report:',out/'report.json',flush=True)

if __name__=='__main__': main()
