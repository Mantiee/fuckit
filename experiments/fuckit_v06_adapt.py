"""Fuckit v0.6: online prediction under unannounced A/B/A changes.
Diagnostic, not RL or evidence of general intelligence. Native PyTorch CUDA.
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
from torch import nn
import torch.nn.functional as F

D, H, K, T = 12, 64, 16, 64
BASES = [('rls', x) for x in (0.90, 0.97, 1.0)] + [('sgd', x) for x in (0.5, 2.0, 4.0)] + [('switch', x) for x in (0.5, 2.0, 4.0)]


def worlds(seed, n, device, ood=False, novel=False):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randint(0, 2, (T, n, 8), generator=g, device=device).float()*2-1
    x = torch.cat((x, x[..., :4]*x[..., 4:]), -1)/math.sqrt(D)
    w = torch.randn(3, n, D, generator=g, device=device)
    s1 = torch.randint(12 if ood else 16, 20 if ood else 24, (n,), generator=g, device=device)
    s2 = torch.randint(44 if ood else 36, 52 if ood else 44, (n,), generator=g, device=device)
    t = torch.arange(T, device=device)[:, None]
    phase = (t >= s1) & (t < s2)
    active = torch.where(phase[..., None], w[1], w[0])
    if novel:
        active = torch.where((t >= s2)[..., None], w[2], active)
    logit = (x*active).sum(-1)
    y = (logit > 0) ^ (torch.rand(T, n, generator=g, device=device) < .1)
    return x, y.float(), s1, s2


class Brain(nn.Module):
    def __init__(self):
        super().__init__()
        self.key = nn.Linear(D, K)
        self.rnn = nn.GRUCell(K+D+2, H)
        self.out = nn.Linear(H, 1)
        self.alpha = nn.Parameter(torch.tensor(-1.0))
        self.gain = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, y, plastic):
        n = x.shape[1]
        h = x.new_zeros(n, H)
        m = x.new_zeros(n, K)
        prevx = x.new_zeros(n, D)
        prevy = x.new_zeros(n)
        keys = F.normalize(self.key(x), dim=-1, eps=1e-6)
        out = []
        for t in range(x.shape[0]):
            k = keys[t]
            read = (m*k).sum(-1) if plastic else prevy*0
            h = self.rnn(torch.cat((k, prevx, prevy[:, None], read[:, None]), -1), h)
            pred = self.out(h).squeeze(-1) + (self.gain*read if plastic else 0)
            out.append(pred)
            # Current label is observed ONLY after predicting. No test-time gradients.
            if plastic:
                m = m + torch.sigmoid(self.alpha)*k*((2*y[t]-1)-read).unsqueeze(-1)
            prevx, prevy = x[t], 2*y[t]-1
        return torch.stack(out)


def classical(x, y, kind, rate):
    if kind == "switch":
        return switching(x,y,rate)
    n = x.shape[1]
    w = x.new_zeros(n, D)
    P = torch.eye(D, device=x.device).expand(n, D, D).clone()*4 if kind == 'rls' else None
    out = []
    for t in range(x.shape[0]):
        z = x[t]
        p = (z*w).sum(-1)
        out.append(p)
        if kind == 'rls':
            pz = torch.bmm(P, z.unsqueeze(-1)).squeeze(-1)
            k = pz/(rate+(z*pz).sum(-1, keepdim=True))
            w = w + k*((2*y[t]-1)-p).unsqueeze(-1)
            P = (P-k.unsqueeze(-1)*pz.unsqueeze(-2))/rate
        else:
            w = w + rate*(y[t]-p.sigmoid()).unsqueeze(-1)*z
    return torch.stack(out)


def switching(x,y,rate):
    # Mixture of online logistic experts, each hypothesizing a different A/B/A schedule.
    # Broad public prior; no actual change times, phase labels, or future observations.
    n=x.shape[1]
    grid=torch.cartesian_prod(torch.arange(12,25,4,device=x.device),torch.arange(36,53,4,device=x.device))
    e=grid.shape[0]
    wa=x.new_zeros(e,n,D); wb=torch.zeros_like(wa)
    logw=x.new_zeros(e,n)
    out=[]
    for t in range(x.shape[0]):
        use_b=((t>=grid[:,0]) & (t<grid[:,1]))[:,None,None]
        z=x[t][None]
        p=(torch.where(use_b,wb,wa)*z).sum(-1).sigmoid()
        mix=(logw.softmax(0)*p).sum(0)
        out.append(mix-.5)
        err=y[t][None]-p
        dw=rate*err[...,None]*z
        wa=wa+torch.where(use_b,0.,dw); wb=wb+torch.where(use_b,dw,0.)
        logw=logw+torch.where(y[t][None].bool(),p,1-p).clamp_min(1e-6).log()
        logw=logw-logw.logsumexp(0,keepdim=True)
    return torch.stack(out)


def metrics(p, data):
    _, y, a, b = data
    ok = ((p > 0) == y.bool()).float()
    t = torch.arange(y.shape[0], device=y.device)[:, None]
    def avg(mask):
        return ok[mask.expand_as(ok)].mean().item()
    return dict(accuracy=ok.mean().item(), A_early=avg(t<8),
                B_first8=avg((t>=a)&(t<a+8)),
                A_return8=avg((t>=b)&(t<b+8)),
                A_before_switch8=avg((t>=a-8)&(t<a)))


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def timed(fn, device):
    sync(device); start = time.perf_counter()
    result = fn(); sync(device)
    return result, time.perf_counter()-start


def smoke(device):
    d = worlds(123, 8, device)
    x,y,a,b = d
    assert x.shape == (T,8,D) and (a<b).all() and (b+8<=T).all()
    assert all(torch.equal(u,v) for u,v in zip(d,worlds(123,8,device)))
    xn,yn,an,bn=worlds(123,8,device,novel=True)
    assert torch.equal(x,xn) and torch.equal(a,an) and torch.equal(b,bn)
    assert torch.equal(y[torch.arange(T,device=device)[:,None]<b],yn[torch.arange(T,device=device)[:,None]<b])
    torch.manual_seed(8)
    net = Brain().to(device)
    with torch.no_grad():
        for mode in (False,True):
            p=net(x,y,mode)
            changed=y.clone(); changed[20:]=1-changed[20:]
            q=net(x,changed,mode)
            assert torch.equal(p[:21],q[:21]), 'future-label leak'
            assert torch.isfinite(p).all()
            assert p.shape == y.shape and torch.equal(p,net(x,y,mode))
        for kind,rate in BASES:
            p=classical(x,y,kind,rate)
            q=classical(x,changed,kind,rate)
            assert torch.equal(p[:21],q[:21]) and torch.isfinite(p).all()
        assert 0<=metrics(p,d)['accuracy']<=1
    # No CPU neural training: gradient check only on CUDA, no optimizer update.
    if device.type=='cuda':
        p=net(x,y,True); F.binary_cross_entropy_with_logits(p,y).backward()
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in net.parameters())
    print('SMOKE PASS',device,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--cpu-smoke',action='store_true')
    ap.add_argument('--updates',type=int,default=80)
    ap.add_argument('--batch',type=int,default=256)
    ap.add_argument('--eval-batch',type=int,default=512)
    ap.add_argument('--seeds',type=int,nargs='+',default=[601,602,603])
    ap.add_argument('--max-seconds',type=float,default=900)
    args=ap.parse_args()
    if args.cpu_smoke:
        torch.set_num_threads(1); smoke(torch.device('cpu')); return
    if not torch.cuda.is_available():
        raise SystemExit('CUDA required; use --cpu-smoke for logic checks only.')
    if min(args.updates,args.batch,args.eval_batch,args.max_seconds)<=0 or len(set(args.seeds))!=len(args.seeds) or not all(1<=s<10000 for s in args.seeds):
        ap.error('positive counts and unique seeds 1..9999 required')
    device=torch.device('cuda')
    print(torch.cuda.get_device_name(0), flush=True)
    if args.smoke:
        smoke(device); return
    start=time.perf_counter(); stop=threading.Event()
    progress={'phase':'initialization','updates':0,'steps':0}
    target=len(args.seeds)*2*args.updates
    def telemetry():
        while not stop.is_set():
            elapsed=time.perf_counter()-start; u=progress['updates']
            rate=progress['steps']/max(elapsed,.001)
            eta=elapsed*(target-u)/u if u else None
            try:
                import psutil
                cpu=f'CPU {psutil.cpu_percent():.0f}% RAM {psutil.virtual_memory().percent:.0f}%'
            except ImportError: cpu='CPU/RAM unavailable (install psutil)'
            try:
                kw={'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}
                gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw','--format=csv,noheader,nounits'],text=True,timeout=2,**kw).strip().splitlines()[0]
            except Exception: gpu='unavailable'
            print(f'[{progress["phase"]}] {u}/{target} updates | elapsed={elapsed:.1f}s train ETA={eta:.1f}s + eval' if eta is not None else f'[{progress["phase"]}] {u}/{target} updates | elapsed={elapsed:.1f}s ETA=unknown',end='',flush=True)
            print(f' | {rate:.0f} train interactions/s | {cpu} | GPU %/MiB/totalMiB/C/W: {gpu}',flush=True)
            stop.wait(5)
    out=Path('fuckit_v06_runs')/time.strftime('%Y%m%d_%H%M%S'); out.mkdir(parents=True,exist_ok=False)
    report={'config':vars(args),'task':'online supervised binary prediction, hidden A/B/A vs paired A/B/C, 10% label noise','status':'running','seeds':{},'parameters':sum(p.numel() for p in Brain().parameters()),'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0)}
    def save():
        report['wall_seconds']=time.perf_counter()-start
        tmp=out/'report.tmp'; tmp.write_text(json.dumps(report,indent=2),encoding='utf-8'); tmp.replace(out/'report.json')
    thread=threading.Thread(target=telemetry,daemon=True); thread.start()
    def budget():
        if time.perf_counter()-start>args.max_seconds: raise TimeoutError('soft wall-time budget reached')
    try:
        smoke(device)
        for seed in args.seeds:
            row={}; report['seeds'][str(seed)]=row
            # Distinct fixed validation and test streams, identical for all arms.
            val=worlds(10_000_000+seed,args.eval_batch,device)
            test=worlds(20_000_000+seed,args.eval_batch,device)
            ood=worlds(30_000_000+seed,args.eval_batch,device,True)
            test_novel=worlds(20_000_000+seed,args.eval_batch,device,novel=True)
            ood_novel=worlds(30_000_000+seed,args.eval_batch,device,True,True)
            cases=[('ID',test),('OOD',ood),('ID_novel',test_novel),('OOD_novel',ood_novel)]
            progress['phase']=f'{seed} classical qualification'
            scores={}; costs={}
            with torch.no_grad():
                for kind,rate in BASES:
                    budget(); name=f'{kind}_{rate}'
                    p,sec=timed(lambda:classical(val[0],val[1],kind,rate),device)
                    scores[name]=metrics(p,val); costs[name]=sec
                best=max(scores,key=lambda k:scores[k]['accuracy'])
                kind,rate=next((k,r) for k,r in BASES if f'{k}_{r}'==best)
                row['classical_validation']=scores
                row['classical_selection_seconds']=sum(costs.values())
                row['classical_choice']=best
                row['classical']={}
                for label,data in cases:
                    p,sec=timed(lambda:classical(data[0],data[1],kind,rate),device)
                    row['classical'][label]=dict(metrics(p,data),seconds=sec)
            print(f'seed {seed} classical {best}: {row["classical"]}',flush=True); save()
            for name,plastic in [('recurrent',False),('plastic',True)]:
                torch.manual_seed(seed); net=Brain().to(device); opt=torch.optim.AdamW(net.parameters(),lr=0.002)
                progress['phase']=f'{seed} {name} training'
                sync(device); train_start=time.perf_counter(); row[name]={'updates':0}
                for i in range(args.updates):
                    budget()
                    x,y,_,_=worlds(seed*100000+i,args.batch,device)
                    opt.zero_grad(set_to_none=True)
                    loss=F.binary_cross_entropy_with_logits(net(x,y,plastic),y)
                    loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step()
                    sync(device)
                    if not torch.isfinite(loss).item(): raise RuntimeError('nonfinite loss')
                    progress['updates']+=1; progress['steps']+=args.batch*T
                    row[name]['updates']=i+1
                row[name]['training_seconds']=time.perf_counter()-train_start
                row[name]['train_interactions']=args.updates*args.batch*T
                row[name]['last_loss']=loss.item()
                torch.save({'model':net.state_dict(),'seed':seed,'plastic':plastic,'updates':args.updates},out/f'{seed}_{name}.pt')
                progress['phase']=f'{seed} {name} evaluation'
                net.eval()
                with torch.no_grad():
                    for mode,enabled in ([(name,plastic),('plastic_disabled',False)] if plastic else [(name,False)]):
                        dest=row.setdefault(mode,{})
                        for label,data in cases:
                            budget(); p,sec=timed(lambda:net(data[0],data[1],enabled),device)
                            dest[label]=dict(metrics(p,data),seconds=sec)
                        print(f'seed {seed} {mode}: {dest}',flush=True); save()
        gate={}
        for domain in ('ID','OOD'):
            gate[domain]={}
            for control in ('recurrent','plastic_disabled','classical'):
                ds=[r['plastic'][domain]['accuracy']-r[control][domain]['accuracy'] for r in report['seeds'].values()]
                rs=[r['plastic'][domain]['A_return8']-r[control][domain]['A_return8'] for r in report['seeds'].values()]
                bs=[r['plastic'][domain]['B_first8']-r[control][domain]['B_first8'] for r in report['seeds'].values()]
                reuse=[(r['plastic'][domain]['A_return8']-r['plastic'][domain+'_novel']['A_return8'])-(r[control][domain]['A_return8']-r[control][domain+'_novel']['A_return8']) for r in report['seeds'].values()]
                gate[domain][control]={'accuracy_deltas':ds,'return8_deltas':rs,'B_first8_deltas':bs,'reuse_advantage_deltas':reuse,'mean_delta':sum(ds)/len(ds),'pass':all(d>0 for d in ds) and sum(ds)/len(ds)>=.02 and sum(rs)>0 and sum(bs)>0 and sum(reuse)>0}
        report['gate']=gate
        report['decision']='GO_REPLICATE_ONLY' if len(args.seeds)>=3 and all(c['pass'] for g in gate.values() for c in g.values()) else 'NO_GO_SCALE'
        report['status']='complete'
        print(json.dumps(gate,indent=2),report['decision'],flush=True)
    except (TimeoutError,KeyboardInterrupt) as e:
        report['status']='partial'; report['error']=str(e)
    except Exception as e:
        report['status']='failed'; report['error']=repr(e); raise
    finally:
        stop.set(); save(); print('Report:',out/'report.json',flush=True)
    if report['status']!='complete':
        raise SystemExit(2)


if __name__=='__main__':
    main()
