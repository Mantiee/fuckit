"""Persistent parallel Crafter training; synchronous PPO, 32 worlds / 12 workers.
Requires earlier v05_crafter, v05_validate, v05_replicate and v05_speed_fixed files.
No CPU neural training, no architecture changes. Patched Crafter and larger batch
make this a new matched experiment, not an exact replay of previous runs.
"""
import argparse
import datetime as dt
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace


def sim_worker(conn):
    try:
        import numpy as np
        import crafter
        from fuckit_v05_speed_fixed import patch_crafter
        patch_crafter()
        slots = {}
        while True:
            op, key, payload = conn.recv()
            if op == 'stop':
                break
            if op == 'init':
                seeds, length = payload
                envs = [crafter.Env(seed=int(s), length=length) for s in seeds]
                frames = [e.reset() for e in envs]
                slots[key] = (envs, frames)
                conn.send(('ok', np.stack(frames)))
            elif op == 'drop':
                slots.pop(key, None)
                conn.send(('ok', None))
            elif op == 'step':
                actions, active, reset_on_done = payload
                envs, frames = slots[key]
                rewards = np.zeros(len(envs), dtype=np.float32)
                done = np.zeros(len(envs), dtype=np.bool_)
                achievements = [None] * len(envs)
                for i, e in enumerate(envs):
                    if not active[i]:
                        continue
                    o, r, d, info = e.step(int(actions[i]))
                    rewards[i] = r
                    done[i] = d
                    if d:
                        achievements[i] = {k:int(v>0) for k,v in info['achievements'].items()}
                        if reset_on_done:
                            o = e.reset()
                    frames[i] = o
                conn.send(('ok', (np.stack(frames), rewards, done, achievements)))
            else:
                raise ValueError(op)
    except EOFError:
        pass
    except BaseException:
        try: conn.send(('error', traceback.format_exc()))
        except Exception: pass
    finally:
        conn.close()


class Pool:
    def __init__(self, workers):
        self.ctx = mp.get_context('spawn')
        self.procs, self.conns, self.groups = [], [], {}
        try:
            for i in range(workers):
                a,b = self.ctx.Pipe()
                p = self.ctx.Process(target=sim_worker, args=(b,), daemon=True)
                p.start(); b.close(); self.procs.append(p); self.conns.append(a)
                print(f'worker {i+1}/{workers} started', flush=True)
        except BaseException:
            self.close(); raise

    def exchange(self, ids, op, key, payloads):
        from fuckit_v05_speed_fixed import recv
        for i,payload in zip(ids,payloads):
            self.conns[i].send((op,key,payload))
        return [recv(self.conns[i], timeout=90) for i in ids]

    def init(self,key,seeds,life):
        import numpy as np
        n = len(seeds)
        ids = list(range(min(n,len(self.conns))))
        parts = np.array_split(np.arange(n),len(ids))
        self.groups[key] = (ids,parts)
        return np.concatenate(self.exchange(ids,'init',key, [([seeds[j] for j in p],life) for p in parts]))

    def step(self,key,actions,active,reset):
        import numpy as np
        ids,parts = self.groups[key]
        out = self.exchange(ids,'step',key, [(actions[p],active[p],reset) for p in parts])
        return (*[np.concatenate([x[i] for x in out]) for i in range(3)], [a for x in out for a in x[3]])

    def drop(self,key):
        ids,_ = self.groups.pop(key)
        self.exchange(ids,'drop',key,[None]*len(ids))

    def close(self):
        for c in self.conns:
            try: c.send(('stop',None,None))
            except (OSError, EOFError): pass
        for p in self.procs:
            p.join(2)
            if p.is_alive(): p.terminate(); p.join(2)
        for c in self.conns: c.close()


def main():
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'
    import numpy as np
    import torch
    import psutil
    import fuckit_v05_crafter as core
    from fuckit_v05_speed_fixed import patch_crafter
    from fuckit_v05_validate import metrics, format_time
    from fuckit_v05_replicate import Telemetry
    import crafter
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--envs',type=int,default=32)
    p.add_argument('--rounds',type=int,default=32)
    p.add_argument('--seeds',type=int,nargs='+',default=[4,5,6])
    p.add_argument('--episodes',type=int,default=32)
    p.add_argument('--max-seconds',type=float,default=900)
    args=p.parse_args()
    if min(args.workers,args.envs,args.rounds,args.episodes,args.max_seconds)<=0 or not args.seeds or len(set(args.seeds))!=len(args.seeds) or not all(1<=s<=10000 for s in args.seeds):
        p.error('Positive counts and unique seeds 1..10000 required')
    if args.workers>min(os.cpu_count() or 1,args.envs):
        p.error('Workers must not exceed CPU logical cores or training worlds')
    if not torch.cuda.is_available() or '3090' not in torch.cuda.get_device_name(0):
        raise SystemExit('RTX 3090 CUDA required')
    if psutil.virtual_memory().available < 4*2**30:
        raise SystemExit('Need at least 4 GiB available RAM to start')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    patch_crafter()
    device=torch.device('cuda:0')
    cfg=SimpleNamespace(envs=args.envs,horizon=32,epochs=2,life=512)
    out=Path('fuckit_v05_runs')/dt.datetime.now().strftime('%Y%m%d_%H%M%S_parallel_train')
    out.mkdir(parents=True,exist_ok=False)
    report=dict(args=vars(args),training_config=vars(cfg),seeds={},status='running',limitations='Stable-order Crafter patch; larger PPO batch than previous runs; three new seeds; no exact numerical comparison to old training. No teacher/evolution. Soft limit between paired updates or evaluation ticks. Persistent CPU workers, GPU PPO.')
    mon=Telemetry(len(args.seeds)*args.rounds*2,len(args.seeds)*args.episodes*4)
    pool=None
    def save():
        report['telemetry']=list(mon.samples)
        report['elapsed_s']=time.perf_counter()-mon.start
        temp=out/'report.tmp'; temp.write_text(json.dumps(report,indent=2),encoding='utf-8'); temp.replace(out/'report.json')
    def expired():
        return time.perf_counter()-mon.start>=args.max_seconds

    class ParallelWorlds:
        def __init__(self,unused,seeds,device,length):
            self.key=f'train_{id(self)}'; self.device=device
            self.envs=list(seeds)  # Learner.update uses only len(w.envs).
            n=len(self.envs)
            self.obs=torch.as_tensor(pool.init(self.key,self.envs,length),device=device)
            self.done=torch.ones(n,dtype=torch.bool,device=device)
            self.pa=torch.zeros(n,dtype=torch.long,device=device)
            self.pr=torch.zeros(n,device=device)
            self.active=np.ones(n,dtype=bool); self.completed=[]
            self.env_s=0.0
        def step(self,actions):
            t=time.perf_counter()
            frames,r,d,ach=pool.step(self.key,actions.cpu().numpy(),self.active,True)
            self.completed.extend(a for a in ach if a is not None)
            self.obs=torch.as_tensor(frames,device=self.device)
            self.pa=actions; self.pr=torch.as_tensor(r,device=self.device); self.done=torch.as_tensor(d,device=self.device)
            self.env_s+=time.perf_counter()-t
            return self.pr,self.done

    @torch.inference_mode()
    def evaluate(net,disable,seeds,name):
        key='eval'; start=time.perf_counter(); n=len(seeds)
        frames=pool.init(key,seeds,cfg.life)
        state=net.initial(n,device) if net is not None else None
        pa=torch.zeros(n,dtype=torch.long,device=device); pr=torch.zeros(n,device=device)
        reset=torch.ones(n,dtype=torch.bool,device=device)
        alive=np.ones(n,dtype=bool); rewards=np.zeros(n); ticks=np.zeros(n,dtype=int)
        rows=[None]*n; rng=[np.random.default_rng(int(s)+719) for s in seeds]
        try:
            while alive.any():
                if expired(): return None
                u=torch.as_tensor([r.random() for r in rng],dtype=torch.float32,device=device)
                if net is None: acts=(u*core.A).long().clamp_max(core.A-1)
                else:
                    logits,_,state=net.tick(torch.as_tensor(frames,device=device),pa,pr,state,reset,disable=disable)
                    acts=(u[:,None]>=logits.softmax(-1).cumsum(-1)).sum(-1).clamp_max(core.A-1)
                frames,r,d,ach=pool.step(key,acts.cpu().numpy(),alive,False)
                rewards+=r; ticks+=alive; mon.ticks+=int(alive.sum())
                for i in np.flatnonzero(alive & d):
                    rows[i]=dict(seed=int(seeds[i]),steps=int(ticks[i]),reward=float(rewards[i]),achievements=ach[i]); mon.done+=1
                alive &= ~d; mon.live=int(alive.sum())
                pa=acts; pr=torch.as_tensor(r,device=device); reset=torch.zeros_like(reset)
            torch.cuda.synchronize()
            return dict(**metrics(rows),seconds=time.perf_counter()-start,episodes=rows)
        finally:
            pool.drop(key)

    old_world=core.Worlds
    print(f'{torch.cuda.get_device_name(0)} | persistent workers={args.workers} | envs={args.envs} | {args.rounds*cfg.envs*cfg.horizon} training steps/arm/seed | seeds={args.seeds}',flush=True)
    try:
        mon.phase='starting persistent CPU workers'; pool=Pool(args.workers)
        core.Worlds=ParallelWorlds
        for seed in args.seeds:
            if expired(): break
            mon.phase=f'seed {seed} initialization'
            learners={name:core.Learner(crafter,plastic,seed,cfg,device) for name,plastic in [('recurrent',False),('plastic',True)]}
            rr=dict(rounds=0,training={},evaluation={}); report['seeds'][str(seed)]=rr
            for i in range(args.rounds):
                if expired(): break
                for name in (('recurrent','plastic') if i%2==0 else ('plastic','recurrent')):
                    l=learners[name]; mon.phase=f'seed {seed} round {i+1}/{args.rounds} {name}'
                    torch.manual_seed(seed*1000000+1000+i)
                    start=time.perf_counter(); e0=l.world.env_s
                    reward,loss=l.update(); elapsed=time.perf_counter()-start
                    mon.train_done+=1; mon.train_time+=elapsed
                    print(f'{mon.phase} steps={l.steps} reward/step={reward:.4f} loss={loss:.4f} elapsed={elapsed:.2f}s steps/s={cfg.envs*cfg.horizon/elapsed:.0f} env+IPC+transfer={l.world.env_s-e0:.2f}s torch={torch.cuda.memory_allocated()/2**20:.0f} MiB',flush=True)
                rr['rounds']+=1
                if rr['rounds']%8==0 or rr['rounds']==args.rounds:
                    for name,l in learners.items():
                        torch.save(dict(model=l.net.state_dict(),optimizer=l.opt.state_dict(),args=dict(vars(cfg),seed=seed,rounds=rr['rounds']),plastic=l.net.plastic),out/f'seed{seed}_{name}.pt')
                    save()
            for name,l in learners.items():
                rr['training'][name]=dict(steps=l.steps,seconds=l.seconds,env_ipc_s=l.world.env_s,completed_lives=len(l.world.completed))
                torch.save(dict(model=l.net.state_dict(),optimizer=l.opt.state_dict(),args=dict(vars(cfg),seed=seed,rounds=rr['rounds']),plastic=l.net.plastic),out/f'seed{seed}_{name}.pt')
                pool.drop(l.world.key); l.net.eval()
            save()
            if rr['rounds']!=args.rounds: break
            seeds=list(range(1_500_000_000+seed*10000,1_500_000_000+seed*10000+args.episodes))
            for name,net,disable in [('random',None,False),('recurrent',learners['recurrent'].net,False),('plastic',learners['plastic'].net,False),('plastic_disabled',learners['plastic'].net,True)]:
                if expired(): break
                mon.phase=f'seed {seed} eval {name}'
                r=evaluate(net,disable,seeds,name)
                if r is None: break
                rr['evaluation'][name]=r; mon.eval_time+=r['seconds']; save()
                print(f'{mon.phase}: score={r["score"]:.4f} achievements={r["mean_achievements"]:.3f} reward={r["mean_reward"]:.3f} seconds={r["seconds"]:.2f}',flush=True)
            del learners,l
            net=None
            if len(rr['evaluation'])!=4: break
        complete=[s for s,r in report['seeds'].items() if r['rounds']==args.rounds and len(r['evaluation'])==4]
        report['comparisons']={}
        for name in ('random','recurrent','plastic_disabled'):
            if not complete: continue
            ds=[report['seeds'][s]['evaluation']['plastic']['score']-report['seeds'][s]['evaluation'][name]['score'] for s in complete]
            result=dict(per_seed_deltas=ds,mean_delta=float(np.mean(ds)),wins=int(sum(d>0 for d in ds)),n=len(ds))
            report['comparisons']['plastic_vs_'+name]=result; print('plastic_vs_'+name,json.dumps(result),flush=True)
        report['status']='complete' if len(complete)==len(args.seeds) else 'partial_budget'
        total_steps=sum(r['training'].get(n,{}).get('steps',0) for r in report['seeds'].values() for n in ('recurrent','plastic'))
        total_s=sum(r['training'].get(n,{}).get('seconds',0) for r in report['seeds'].values() for n in ('recurrent','plastic'))
        report['training_steps_per_s']=total_steps/total_s if total_s else None
        print(report['status'], 'training steps/s=',report['training_steps_per_s'],'elapsed=',format_time(time.perf_counter()-mon.start),flush=True)
    except BaseException as e:
        report['status']='error_or_interrupt'; report['error']=repr(e); raise
    finally:
        core.Worlds=old_world
        if pool: pool.close()
        mon.close(); save(); print('Report:',out/'report.json',flush=True)

if __name__=='__main__':
    mp.freeze_support()
    main()
