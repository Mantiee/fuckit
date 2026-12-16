"""Frozen Crafter pilot validation, batched CUDA policy, CPU simulator.
Requires fuckit_v05_crafter.py and its original recurrent/plastic checkpoints.
No training. Independent held-out world seeds. One training seed only.
"""
import argparse
import datetime as dt
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
import torch
import crafter
from fuckit_v05_crafter import Brain, A, as_obs
try:
    import psutil
except ImportError:
    psutil = None


def gpu_info():
    exe = shutil.which('nvidia-smi')
    if not exe:
        return 'GPU telemetry unavailable'
    try:
        result = subprocess.run([exe, '--id=0', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=3, check=True)
        u, used, total, temp, power = [v.strip() for v in result.stdout.splitlines()[0].split(',')]
        return f'GPU {u}% VRAM {used}/{total} MiB {temp} C {power} W'
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return 'GPU telemetry unavailable'


def format_time(t):
    return f'{t:.1f}s' if t < 60 else f'{int(t)//60}m {int(t)%60:02d}s'


def metrics(rows):
    keys = sorted(rows[0]['achievements'])
    x = np.asarray([[r['achievements'][k] for k in keys] for r in rows], dtype=np.float64)
    rates = x.mean(axis=0)
    return dict(score=float(np.expm1(np.log1p(100*rates).mean())), mean_achievements=float(rates.sum()), mean_reward=float(np.mean([r['reward'] for r in rows])), success_rates=dict(zip(keys, rates.tolist())))


def bootstrap(a, b):
    keys = sorted(a[0]['achievements'])
    assert [r['seed'] for r in a] == [r['seed'] for r in b]
    x = np.array([[r['achievements'][k] for k in keys] for r in a])
    y = np.array([[r['achievements'][k] for k in keys] for r in b])
    idx = np.random.default_rng(42).integers(len(a), size=(5000, len(a)))
    def score(arr):
        return np.expm1(np.log1p(100*arr[idx].mean(axis=1)).mean(axis=1))
    delta = score(x)-score(y)
    return dict(score_delta=metrics(a)['score']-metrics(b)['score'], conditional_world_bootstrap_95=np.quantile(delta,[.025,.975]).tolist(), mean_achievements_delta=float((x-y).sum(axis=1).mean()))


class Monitor:
    def __init__(self,total):
        self.start = time.perf_counter()
        self.last = self.start
        self.total = total
        self.done = 0
        self.ticks = 0
        self.process = psutil.Process() if psutil else None
        self.samples = []
        if psutil:
            psutil.cpu_percent(None)
            self.process.cpu_percent(None)

    def log(self, name, live, force=False):
        now = time.perf_counter()
        if not force and now-self.last < 5:
            return
        elapsed = now-self.start
        eta = elapsed*(self.total-self.done)/self.done if self.done else None
        cpu = 'CPU/RAM unavailable (install psutil)'
        if psutil:
            ram = psutil.virtual_memory()
            cpu = f'CPU {psutil.cpu_percent(None):.0f}% process {self.process.cpu_percent(None):.0f}% RAM {ram.percent:.0f}% RSS {self.process.memory_info().rss/2**20:.0f} MiB'
        gpu = gpu_info()
        alloc = torch.cuda.memory_allocated()/2**20
        print(f'[{name}] episodes {self.done}/{self.total} ({100*self.done/self.total:.1f}%) active={live} elapsed={format_time(elapsed)} ETA={format_time(eta) if eta is not None else "collecting"} steps/s={self.ticks/max(elapsed,1e-6):.1f} | {cpu} | {gpu} | torch={alloc:.0f} MiB',flush=True)
        self.samples.append(dict(arm=name,elapsed_s=elapsed,completed=self.done,active=live,environment_steps=self.ticks,eta_s=eta,cpu_ram=cpu,gpu=gpu,torch_allocated_mib=alloc))
        self.last=time.perf_counter()


@torch.inference_mode()
def evaluate(net, disable, seeds, life, batch, monitor, name, device):
    rows=[]
    start=time.perf_counter()
    for offset in range(0,len(seeds),batch):
        ss=seeds[offset:offset+batch]
        envs=[crafter.Env(seed=int(s),length=life) for s in ss]
        frames=[e.reset() for e in envs]
        n=len(ss)
        state=net.initial(n,device) if net is not None else None
        pa=torch.zeros(n,dtype=torch.long,device=device)
        pr=torch.zeros(n,device=device)
        reset=torch.ones(n,dtype=torch.bool,device=device)
        alive=np.ones(n,dtype=bool)
        rewards=np.zeros(n); ticks=np.zeros(n,dtype=int)
        results=[None]*n
        # Common random uniforms per world and tick, shared across every arm.
        rng=[np.random.default_rng(int(s)+719) for s in ss]
        while alive.any():
            u=torch.as_tensor([r.random() for r in rng],dtype=torch.float32,device=device)
            if net is None:
                acts=(u*A).long().clamp_max(A-1)
            else:
                logits,_,state=net.tick(as_obs(frames,device),pa,pr,state,reset,disable=disable)
                cdf=logits.softmax(-1).cumsum(-1)
                acts=(u[:,None]>=cdf).sum(-1).clamp_max(A-1)
            actions=acts.tolist()
            last_r=np.zeros(n,dtype=np.float32)
            for i,env in enumerate(envs):
                if not alive[i]:
                    continue
                o,r,d,info=env.step(int(actions[i]))
                frames[i]=o; last_r[i]=r; rewards[i]+=r; ticks[i]+=1
                monitor.ticks+=1
                if d:
                    alive[i]=False
                    results[i]=dict(seed=int(ss[i]),steps=int(ticks[i]),reward=float(rewards[i]),achievements={k:int(v>0) for k,v in info['achievements'].items()})
                    monitor.done+=1
            pa=acts
            pr=torch.as_tensor(last_r,device=device)
            reset=torch.zeros_like(reset)
            monitor.log(name,int(alive.sum()))
        rows.extend(results)
        monitor.log(name,0,force=True)
    torch.cuda.synchronize()
    result=metrics(rows)
    result.update(seconds=time.perf_counter()-start,episodes=rows)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path('fuckit_v05_runs/20261216_080920_crafter'))
    p.add_argument('--episodes',type=int,default=32)
    p.add_argument('--batch',type=int,default=8)
    args=p.parse_args()
    if min(args.episodes,args.batch)<=0:
        p.error('episode and batch counts must be positive')
    if not torch.cuda.is_available() or '3090' not in torch.cuda.get_device_name(0):
        raise SystemExit('RTX 3090 CUDA required')
    device=torch.device('cuda:0')
    torch.set_float32_matmul_precision('high')
    print(torch.cuda.get_device_name(0),torch.__version__,torch.version.cuda,flush=True)
    models={}
    settings={}
    for name in ('recurrent','plastic'):
        path=args.run/f'{name}.pt'
        if not path.is_file():
            raise SystemExit(f'Checkpoint not found: {path}')
        ck=torch.load(path,map_location=device,weights_only=True)
        net=Brain(name=='plastic').to(device)
        net.load_state_dict(ck['model']); net.eval()
        models[name]=net; settings[name]=ck['args']
    if settings['recurrent']!=settings['plastic']:
        raise SystemExit('Checkpoint arguments differ')
    life=int(settings['plastic']['life'])
    seeds=list(range(1_100_000_000,1_100_000_000+args.episodes))
    arms=[('random',None,False),('recurrent',models['recurrent'],False),('plastic',models['plastic'],False),('plastic_disabled',models['plastic'],True)]
    out=args.run/('validate_'+dt.datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True,exist_ok=False)
    report=dict(checkpoints=str(args.run),train_args=settings['plastic'],world_seeds=seeds,batch=args.batch,evaluation={},comparisons={},limitations='Single training seed. Bootstrap conditional on frozen checkpoints, not across training seeds. Batched timings are not directly comparable to previous sequential evaluation.')
    monitor=Monitor(args.episodes*len(arms))
    print(f'FROZEN VALIDATION: {args.episodes} fresh worlds per arm; batch={args.batch}, life={life}; no training.',flush=True)
    def save():
        report['telemetry']=monitor.samples
        (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    for name,net,disable in arms:
        monitor.log(name,0,force=True)
        result=evaluate(net,disable,seeds,life,args.batch,monitor,name,device)
        report['evaluation'][name]=result
        print(f'{name:17s} score={result["score"]:.4f} achievements={result["mean_achievements"]:.3f} reward={result["mean_reward"]:.3f} seconds={result["seconds"]:.2f}',flush=True)
        save()
    for name in ('random','recurrent','plastic_disabled'):
        r=bootstrap(report['evaluation']['plastic']['episodes'],report['evaluation'][name]['episodes'])
        report['comparisons']['plastic_vs_'+name]=r
        print('plastic_vs_'+name, json.dumps(r),flush=True)
    report['elapsed_s']=time.perf_counter()-monitor.start
    save()
    print('VALIDATION_COMPLETE',format_time(report['elapsed_s']), 'Report:',out/'report.json',flush=True)

if __name__=='__main__':
    main()
