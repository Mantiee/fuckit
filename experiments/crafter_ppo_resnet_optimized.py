"""Crafter PPO ResNet qualification, native Windows CUDA, no Fuckit model.
Pinned upstream PPO model/algorithm/storage; custom runner for profiling/checkpoints.
Default --smoke: one full 4096-step rollout + 24 optimizer minibatches, not science.
--train: 3 fixed seeds, 245 updates each; --out existing directory resumes.
"""
import argparse
import datetime
import hashlib
import importlib.metadata
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
import traceback
import urllib.request

REV = "9abbce6459a9208a5c0132ae9f38c5c05ca4d543"
UP = "https://raw.githubusercontent.com/snu-mllab/Achievement-Distillation/" + REV + "/"
FILES = {
    "model/base.py": "8730c103c3583bbfed8000e6f4732352db5a7309",
    "model/ppo.py": "f65d0f1c5cebe825da2fc692d2691605c09818a6",
    "algorithm/base.py": "00e4d926fa24ec676e6e478a40d9a2037eab4830",
    "algorithm/ppo.py": "b1eb9d6d9474dceaf2276421ebf8fcf8cb0fba3a",
    "storage.py": "68854516e10586b22f9204c4f3f5f6e62eb2d661",
    "impala_cnn.py": "198531d7f4c5f949c26a2065c79e80873e2363c8",
    "action_head.py": "53e6e9e9401570c75fb5ca700f0f1fd7778a8c2e",
    "mse_head.py": "9a1537925195e00a254d0ca5a1509e990fe074cc",
    "torch_util.py": "9d17c28b9bbbc9c71fb2a57f7d4cfaa32ded58c2",
    "normalize.py": "b8398b18971bfa62ec37c57a8e2687f00a202e61",
    "constant.py": "09ea7d7ad7088bb00b80af37fdbab997db7203ef",
}
PATCH_REV = "8e25a269e071610aa6ef42312b7e5336123a44b1"
PATCH_SHA = "054c928106647aa4fa386d0c0df1d5118d7ee5b0"
SEEDS = (2701, 2702, 2703)
BUDGETS = (32768, 100000, 250000, 500000, 1000000)
N, H, UPDATES = 8, 512, 245
BATCH = N * H
MODEL = dict(hidsize=1024, impala_kwargs=dict(chans=[64,128,128], outsize=256,
    nblock=2, post_pool_groups=1, init_norm_kwargs=dict(batch_norm=False,
    group_norm_groups=1)), dense_init_norm_kwargs=dict(layer_norm=True))
ALGO = dict(ppo_nepoch=3, ppo_nbatch=8, clip_param=.2, vf_loss_coef=.5,
    ent_coef=.01, lr=3e-4, max_grad_norm=.5)

def blob(b):
    return hashlib.sha1(("blob %d\0" % len(b)).encode() + b).hexdigest()

def verified(path, url, sha):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(url, timeout=30) as r:
            b = r.read()
        if blob(b) != sha:
            raise RuntimeError("upstream hash mismatch: " + str(path.name))
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(b)
        os.replace(tmp, path)
    if blob(path.read_bytes()) != sha:
        raise RuntimeError("cached hash mismatch: " + str(path.name))

def bootstrap(root):
    for name, sha in FILES.items():
        verified(root/"achievement_distillation"/name, UP+"achievement_distillation/"+name, sha)
    for name in ("", "model", "algorithm"):
        p = root/"achievement_distillation"/name/"__init__.py"
        if p.exists() and p.read_bytes() != b"":
            raise RuntimeError("unexpected upstream package initializer")
        p.touch()
    verified(root/"ppo.yaml", UP+"configs/ppo.yaml", "6e3faf3a8ea030ed39f5813cfb9e802c19c48ac4")
    verified(root/"fuckit_v05_speed_fixed.py",
        "https://raw.githubusercontent.com/Mantiee/fuckit/"+PATCH_REV+"/experiments/fuckit_v05_speed_fixed.py", PATCH_SHA)

def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)

def metrics(rows, tasks, cutoff=None):
    rows = [r for r in rows if cutoff is None or r["end_step"] <= cutoff]
    if not rows:
        return None
    rates = {k: 100*sum(r["achievements"][k]>0 for r in rows)/len(rows) for k in tasks}
    return dict(episodes=len(rows), score=math.expm1(sum(math.log1p(x) for x in rates.values())/len(tasks)),
        success_rates=rates, mean_reward=sum(r["reward"] for r in rows)/len(rows))

def digest(frame):
    return hashlib.sha256(frame.tobytes()).hexdigest()

def worker(conn, root):
    try:
        import numpy as np
        import crafter
        sys.path.insert(0, root)
        from fuckit_v05_speed_fixed import patch_crafter
        from achievement_distillation.constant import TASKS
        patch_crafter()
        groups = {}
        while True:
            op, key, payload = conn.recv()
            t = time.perf_counter()
            if op == "stop":
                return
            if op == "init":
                seeds, resume = payload
                slots = []
                for i, seed in enumerate(seeds):
                    e = crafter.Env(seed=int(seed))
                    assert e._length == 10000 and e.action_space.n == 17
                    old = resume[i] if resume is not None else None
                    if old:
                        if old["seed"] != int(seed): raise RuntimeError("restore seed mismatch")
                        e._episode = old["episode"]-1
                    frame = e.reset()
                    history, total = [], 0.
                    if old:
                        for a in old["actions"]:
                            frame, r, done, _ = e.step(a)
                            if done:
                                raise RuntimeError("unexpected terminal during restore")
                            total += float(r)
                            history.append(a)
                        if digest(frame) != old["frame_sha"] or abs(total-old["reward"]) > 1e-8:
                            raise RuntimeError("checkpoint replay mismatch")
                    slots.append(dict(env=e, seed=int(seed), frame=frame, actions=history, reward=total))
                groups[key] = slots
                data = np.stack([s["frame"] for s in slots])
            elif op == "step":
                acts, active, reset = payload
                slots = groups[key]
                n = len(slots)
                rewards = np.zeros(n, np.float32)
                dones = np.zeros(n, bool)
                success = np.zeros((n,len(TASKS)), np.int64)
                rows = [None]*n
                for i,s in enumerate(slots):
                    if not active[i]:
                        continue
                    a = int(acts[i])
                    e = s["env"]
                    frame,r,d,info = e.step(a)
                    s["actions"].append(a)
                    s["reward"] += float(r)
                    rewards[i],dones[i] = r,d
                    ach = {k:int(info["achievements"][k]) for k in TASKS}
                    success[i] = [int(ach[k]>0) for k in TASKS]
                    if d:
                        rows[i] = dict(seed=s["seed"], episode=int(e._episode),
                            length=len(s["actions"]), reward=s["reward"], achievements=ach)
                        if reset:
                            frame=e.reset()
                            s["actions"],s["reward"] = [],0.
                    s["frame"]=frame
                data=(np.stack([s["frame"] for s in slots]),rewards,dones,success,rows)
            elif op == "snapshot":
                data=[dict(seed=s["seed"],episode=int(s["env"]._episode),actions=s["actions"][:],
                    reward=s["reward"],frame_sha=digest(s["frame"])) for s in groups[key]]
            elif op == "drop":
                del groups[key]
                data=None
            else:
                raise RuntimeError("bad worker operation")
            conn.send(("ok", data, time.perf_counter()-t))
    except EOFError:
        pass
    except BaseException:
        try:
            conn.send(("error", traceback.format_exc(), 0.))
        except Exception:
            pass
    finally:
        conn.close()

class Pool:
    def __init__(self, root, n):
        self.conns,self.procs,self.groups=[],[],{}
        self.pending={}
        ctx=mp.get_context("spawn")
        try:
            for i in range(n):
                a,b=ctx.Pipe()
                p=ctx.Process(target=worker,args=(b,str(root)),daemon=True)
                p.start();b.close()
                self.conns.append(a);self.procs.append(p)
                print("worker",i+1,"/",n,flush=True)
        except BaseException:
            self.close()
            raise
    def exchange(self, ids, op, key, payloads):
        t=time.perf_counter()
        for i,p in zip(ids,payloads):
            self.conns[i].send((op,key,p))
        rows,times=[],[]
        for i in ids:
            if not self.conns[i].poll(90):
                raise TimeoutError("Crafter worker timeout")
            status,data,elapsed=self.conns[i].recv()
            if status!="ok":
                raise RuntimeError(data)
            rows.append(data);times.append(elapsed)
        return rows,dict(exchange_s=time.perf_counter()-t,worker_max_s=max(times),worker_sum_s=sum(times))
    def init(self,key,seeds,resume=None):
        import numpy as np
        ids=list(range(min(len(seeds),len(self.conns))))
        parts=[list(map(int,p)) for p in np.array_split(np.arange(len(seeds)),len(ids))]
        self.groups[key]=(ids,parts)
        z,t=self.exchange(ids,"init",key,[([seeds[j] for j in p],
            None if resume is None else [resume[j] for j in p]) for p in parts])
        return np.concatenate(z),t
    def step(self,key,acts,active,reset):
        import numpy as np
        ids,parts=self.groups[key]
        z,t=self.exchange(ids,"step",key,[([int(acts[j]) for j in p],
            [bool(active[j]) for j in p],reset) for p in parts])
        return (*[np.concatenate([x[i] for x in z]) for i in range(4)],
            [r for x in z for r in x[4]],t)
    def step_async_group(self,key,start,stop,acts,active,reset):
        ids,parts=self.groups[key]
        selected=[]
        t=time.perf_counter()
        for worker_id,part in zip(ids,parts):
            if len(part)!=1:
                raise RuntimeError("group overlap requires one environment per worker")
            j=part[0]
            if start<=j<stop:
                local=j-start
                self.conns[worker_id].send(("step",key,([int(acts[local])],[bool(active[local])],reset)))
                selected.append((worker_id,j))
        self.pending[(key,start,stop)]=(selected,t)

    def step_wait_group(self,key,start,stop):
        import numpy as np
        selected,t0=self.pending.pop((key,start,stop))
        result={}
        worker_times=[]
        for worker_id,j in selected:
            conn=self.conns[worker_id]
            if not conn.poll(90):
                raise TimeoutError("Crafter worker timeout")
            status,data,elapsed=conn.recv()
            if status!="ok":
                raise RuntimeError(data)
            result[j]=data
            worker_times.append(elapsed)
        n=stop-start
        frames=np.empty((n,64,64,3),dtype=np.uint8)
        rewards=np.empty(n,dtype=np.float32)
        dones=np.empty(n,dtype=bool)
        successes=np.empty((n,22),dtype=np.int64)
        rows=[None]*n
        for j in range(start,stop):
            data=result[j-start+start]
            k=j-start
            frames[k]=data[0][0]
            rewards[k]=data[1][0]
            dones[k]=data[2][0]
            successes[k]=data[3][0]
            rows[k]=data[4][0]
        return frames,rewards,dones,successes,rows,dict(
            exchange_s=time.perf_counter()-t0,
            worker_max_s=max(worker_times) if worker_times else 0.,
            worker_sum_s=sum(worker_times))

    def snapshot(self,key):
        ids,_=self.groups[key]
        z,t=self.exchange(ids,"snapshot",key,[None]*len(ids))
        return [r for x in z for r in x],t
    def drop(self,key):
        ids,_=self.groups.pop(key)
        self.exchange(ids,"drop",key,[None]*len(ids))
    def close(self):
        for c in self.conns:
            try: c.send(("stop",None,None))
            except Exception: pass
        for p in self.procs:
            p.join(2)
            if p.is_alive(): p.terminate();p.join(2)
        for c in self.conns: c.close()

class Monitor:
    def __init__(self,out,total,prior=0.):
        import psutil
        self.psutil=psutil;self.out=out;self.total=total;self.prior=prior
        self.start=time.perf_counter();self.train=0;self.ev=0;self.train_s=0.
        self.phase="initialization";self.samples=[];self.stop=threading.Event()
        self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start()
    def elapsed(self):
        return self.prior+time.perf_counter()-self.start
    def loop(self):
        p=self.psutil;proc=p.Process();p.cpu_percent(None)
        while not self.stop.is_set():
            t=time.perf_counter()
            try:
                gpu=subprocess.run(["nvidia-smi","--id=0","--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=2,check=True).stdout.strip()
            except Exception: gpu="unavailable"
            rss=proc.memory_info().rss
            for c in proc.children(recursive=True):
                try: rss+=c.memory_info().rss
                except p.Error: pass
            eta=(self.total-self.train)*self.train_s/max(1,self.train) if self.train_s else None
            row=dict(phase=self.phase,elapsed_s=self.elapsed(),train_steps=self.train,eval_steps=self.ev,
                training_only_eta_s=eta,steps_per_s=self.train/max(self.train_s,1e-9) if self.train_s else None,
                cpu_pct=p.cpu_percent(None),ram_pct=p.virtual_memory().percent,tree_rss_mib=rss/2**20,gpu=gpu)
            self.samples.append(row)
            print(json.dumps(row),flush=True)
            try: atomic_json(self.out/"heartbeat.json",row)
            except OSError: pass
            self.stop.wait(max(0.,5-(time.perf_counter()-t)))
    def close(self):
        self.stop.set();self.thread.join(4)

def parity_test(pool, root):
    import numpy as np
    w=list(range(269900,269908))
    serial=Pool(root,1)
    try:
        a,_=pool.init("parity_a",w);b,_=serial.init("parity_b",w)
        if not np.array_equal(a,b): raise RuntimeError("reset parity")
        rg=np.random.default_rng(2699)
        active=np.ones(N,bool)
        for _ in range(64):
            act=rg.integers(17,size=N)
            x=pool.step("parity_a",act,active,True);y=serial.step("parity_b",act,active,True)
            if not all(np.array_equal(x[i],y[i]) for i in range(4)) or x[4]!=y[4]:
                raise RuntimeError("serial/parallel trace mismatch")
        snap,_=pool.snapshot("parity_a")
        c,_=pool.init("parity_c",w,snap)
        if not np.array_equal(c,x[0]): raise RuntimeError("restore observation mismatch")
        act=rg.integers(17,size=N)
        x=pool.step("parity_a",act,active,True);y=pool.step("parity_c",act,active,True)
        if not all(np.array_equal(x[i],y[i]) for i in range(4)) or x[4]!=y[4]:
            raise RuntimeError("restore continuation mismatch")
        for key in ("parity_a","parity_c"): pool.drop(key)
        return dict(status="pass",physical_steps=64*N*2+2*N+sum(len(z["actions"]) for z in snap),
            note="serial/parallel exact observation/reward/done/achievement parity; restored next step exact")
    finally: serial.close()

def cpu_check(root):
    bootstrap(root)
    for name in FILES:
        p=root/"achievement_distillation"/name
        compile(p.read_bytes(),str(p),"exec")
    compile(Path(__file__).read_bytes(),__file__,"exec")
    tasks=["x","y"]
    rows=[dict(end_step=1,reward=1.,achievements=dict(x=1,y=0)),
          dict(end_step=2,reward=0.,achievements=dict(x=0,y=0))]
    assert abs(metrics(rows,tasks)["score"]-(math.sqrt(51)-1))<1e-12
    assert abs(metrics(rows,tasks,1)["score"]-(math.sqrt(101)-1))<1e-12
    assert metrics(rows,tasks,0) is None
    pool=Pool(root,N)
    try: result=parity_test(pool,root)
    finally: pool.close()
    print(json.dumps(dict(status="CPU_CHECK_PASS",parity=result,upstream_rev=REV)),flush=True)

def summarize_profile(rr):
    rows=rr["updates"]
    if not rows: return {}
    import numpy as np
    wall=sum(r["wall_s"] for r in rows)
    keys=("inference_s","d2h_s","env_and_ipc_s","h2d_s","preprocess_s","storage_s",
          "bootstrap_and_gae_s","optimization_s")
    stages={k:sum(r.get(k,0.) for r in rows) for k in keys}
    stages["other_s"]=max(0.,wall-sum(stages.values()))
    fractions={k:v/wall for k,v in stages.items()}
    return dict(train_update_wall_s=wall,steps_per_s=len(rows)*BATCH/wall,
        update_p50_s=float(np.percentile([r["wall_s"] for r in rows],50)),
        update_p95_s=float(np.percentile([r["wall_s"] for r in rows],95)),
        stages_s=stages, fractions=fractions,
        phase_removal_ceiling={k:1/(1-v) if v<1 else None for k,v in fractions.items()},
        worker_max_sum_s=sum(r["worker_max_s"] for r in rows),
        worker_cpu_wall_sum_s=sum(r["worker_sum_s"] for r in rows),
        env_remainder_s=max(0.,stages["env_and_ipc_s"]-sum(r["worker_max_s"] for r in rows)),
        peak_allocated_mib=max(r["peak_allocated_mib"] for r in rows),
        peak_reserved_mib=max(r["peak_reserved_mib"] for r in rows))


def state_digest(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):
        arr=value.detach().contiguous().cpu().numpy()
        h.update(name.encode("utf-8"));h.update(str(arr.dtype).encode("ascii"));h.update(arr.tobytes())
    return h.hexdigest()

def object_digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")).hexdigest()

def make_fast_classes(RolloutStorage,PPOAlgorithm,torch):
    import torch.nn as nn
    class FastRolloutStorage(RolloutStorage):
        def insert(self,obs,latents,actions,rewards,masks,vpreds,log_probs,successes,model,**kwargs):
            i=self.step
            done=masks==0
            timesteps=torch.where(done,torch.zeros_like(self.timesteps[i]),self.timesteps[i]+1)
            next_successes=torch.where(done,torch.zeros_like(successes),successes)
            self.obs[i+1].copy_(obs)
            self.actions[i].copy_(actions)
            self.rewards[i].copy_(rewards)
            self.masks[i+1].copy_(masks)
            self.vpreds[i].copy_(vpreds)
            self.log_probs[i].copy_(log_probs)
            self.successes[i+1].copy_(next_successes)
            self.timesteps[i+1].copy_(timesteps)
            self.states[i+1].zero_()
            self.step=(i+1)%self.nstep

        def insert_group(self,start,end,obs,latents,actions,rewards,masks,vpreds,log_probs,successes):
            i=self.step
            done=masks==0
            timesteps=torch.where(done,torch.zeros_like(self.timesteps[i,start:end]),self.timesteps[i,start:end]+1)
            next_successes=torch.where(done,torch.zeros_like(successes),successes)
            self.obs[i+1,start:end].copy_(obs)
            self.actions[i,start:end].copy_(actions)
            self.rewards[i,start:end].copy_(rewards)
            self.masks[i+1,start:end].copy_(masks)
            self.vpreds[i,start:end].copy_(vpreds)
            self.log_probs[i,start:end].copy_(log_probs)
            self.successes[i+1,start:end].copy_(next_successes)
            self.timesteps[i+1,start:end].copy_(timesteps)
            self.states[i+1,start:end].zero_()

        def finish_step(self):
            self.step=(self.step+1)%self.nstep

    class FastPPOAlgorithm(PPOAlgorithm):
        def update(self,storage):
            self.model.train()
            pi_values=[];vf_values=[];entropy_values=[]
            for _ in range(self.ppo_nepoch):
                for batch in storage.get_data_loader(self.ppo_nbatch):
                    losses=self.model.compute_losses(**batch,clip_param=self.clip_param)
                    pi_loss=losses["pi_loss"];vf_loss=losses["vf_loss"];entropy=losses["entropy"]
                    loss=pi_loss+self.vf_loss_coef*vf_loss-self.ent_coef*entropy
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(),self.max_grad_norm)
                    self.optimizer.step()
                    pi_values.append(pi_loss.detach())
                    vf_values.append(vf_loss.detach())
                    entropy_values.append(entropy.detach())
            values=torch.stack((torch.stack(pi_values).mean(),
                torch.stack(vf_values).mean(),torch.stack(entropy_values).mean())).cpu().tolist()
            return dict(pi_loss=values[0],vf_loss=values[1],entropy=values[2])
    return FastRolloutStorage,FastPPOAlgorithm

class GraphForward:
    def __init__(self,model,batch,device,torch):
        self.torch=torch
        self.static_obs=torch.zeros((batch,3,64,64),device=device)
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(3):
                model.forward(self.static_obs)
        torch.cuda.current_stream(device).wait_stream(side)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.no_grad():
            self.static_output=model.forward(self.static_obs)
        torch.cuda.synchronize(device)

    def __call__(self,obs):
        self.static_obs.copy_(obs)
        self.graph.replay()
        return self.static_output

def sample_forward(model,forward,torch,uniform=None):
    logits=forward["pi_logits"]
    u=torch.rand_like(logits) if uniform is None else uniform
    u[u==1.0]=0.999
    actions=torch.argmax(logits-torch.log(-torch.log(u)),dim=-1,keepdim=True)
    return dict(latents=forward["latents"],actions=actions,
        log_probs=model.pi_head.log_prob(logits,actions),
        vpreds=model.vf_head.denormalize(forward["vpreds"]))

def compare_forward(model,frames,device,torch,obs_fn,mode,graph):
    with torch.no_grad():
        full=model.forward(obs_fn(frames))
        if mode=="overlap":
            left0=graph(obs_fn(frames[:4]))
            left={k:left0[k].clone() for k in ("latents","pi_logits","vpreds")}
            right=graph(obs_fn(frames[4:]))
            split={k:torch.cat((left[k],right[k]),dim=0) for k in ("latents","pi_logits","vpreds")}
        else:
            split=graph(obs_fn(frames))
        diffs={k:float((full[k]-split[k]).abs().max().item()) for k in ("latents","pi_logits","vpreds")}
        u=torch.rand_like(full["pi_logits"])
        a=sample_forward(model,full,torch,u)["actions"]
        if mode=="overlap":
            la=sample_forward(model,left,torch,u[:4])["actions"]
            ra=sample_forward(model,right,torch,u[4:])["actions"]
            b=torch.cat((la,ra),dim=0)
        else:
            b=sample_forward(model,split,torch,u)["actions"]
        agreement=float((a==b).float().mean().item())
    return dict(max_abs_difference=diffs,action_agreement=agreement,
        pass_parity=agreement==1.0 and max(diffs.values())<=1e-5)

def cpu_check(root):
    import numpy as np
    bootstrap(root)
    parallel=Pool(root,N)
    serial=Pool(root,1)
    try:
        seeds=list(range(269900,269908))
        a,_=parallel.init("parallel",seeds)
        b,_=serial.init("serial",seeds)
        if not np.array_equal(a,b): raise RuntimeError("initial frame mismatch")
        for t in range(64):
            actions=(np.arange(N,dtype=np.int64)+t)%17
            parallel.step_async_group("parallel",0,4,actions[:4],[True]*4,True)
            parallel.step_async_group("parallel",4,8,actions[4:],[True]*4,True)
            pa=parallel.step_wait_group("parallel",0,4)
            pb=parallel.step_wait_group("parallel",4,8)
            ps=[np.concatenate((pa[i],pb[i]),axis=0) for i in range(4)]
            prows=pa[4]+pb[4]
            sr=serial.step("serial",actions,[True]*8,True)
            if not all(np.array_equal(ps[i],sr[i]) for i in range(4)) or prows!=sr[4]:
                raise RuntimeError("async split step differs from serial reference at "+str(t))
        print(json.dumps(dict(status="CPU_OVERLAP_POOL_PASS",physical_steps=512,
            note="64 two-group async transitions match serial eight-environment transitions exactly")),flush=True)
    finally:
        parallel.close()
        serial.close()

def unit_check(root):
    import numpy as np
    import torch
    import gym
    bootstrap(root)
    sys.path.insert(0,str(root))
    from achievement_distillation.storage import RolloutStorage
    from achievement_distillation.model.ppo import PPOModel
    from achievement_distillation.algorithm.ppo import PPOAlgorithm
    FastStorage,FastAlgorithm=make_fast_classes(RolloutStorage,PPOAlgorithm,torch)
    device=torch.device("cpu")
    obs_space=gym.spaces.Box(0,1,shape=(3,64,64),dtype=np.float32)
    act_space=gym.spaces.Discrete(17)
    original=RolloutStorage(2,2,obs_space,act_space,1024,device)
    fast=FastStorage(2,2,obs_space,act_space,1024,device)
    class Encoder:
        def encode(self,x):
            return torch.zeros((x.shape[0],1024),dtype=x.dtype,device=x.device)
    model=Encoder()
    for i in range(2):
        obs=torch.full((2,3,64,64),float(i+1))
        latents=torch.full((2,1024),.25)
        actions=torch.tensor([[i],[i+1]],dtype=torch.long)
        rewards=torch.tensor([[.1],[.2]])
        masks=torch.tensor([[0. if i else 1.],[1.]])
        vpreds=torch.tensor([[.3],[.4]])
        log_probs=torch.tensor([[-.5],[-.6]])
        successes=torch.zeros((2,22),dtype=torch.long)
        if i==0: successes[0,0]=1
        original.insert(obs,latents,actions,rewards,masks,vpreds,log_probs,successes,model)
        fast.insert(obs,latents,actions,rewards,masks,vpreds,log_probs,successes,model)
        for name in ("obs","actions","rewards","masks","vpreds","log_probs","successes","timesteps"):
            if not torch.equal(getattr(original,name),getattr(fast,name)):
                raise RuntimeError("fast storage differs in "+name)
    policy=PPOModel(obs_space,act_space,**MODEL).eval()
    x=torch.rand((2,3,64,64))
    a=policy.forward(x,states=torch.zeros((2,1024)))
    b=policy.forward(x,states=torch.ones((2,1024)))
    for name in ("latents","pi_logits","vpreds"):
        if not torch.equal(a[name],b[name]):
            raise RuntimeError("PPO policy unexpectedly depends on states: "+name)
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight=torch.nn.Parameter(torch.tensor([.37]))
        def compute_losses(self,obs,target,**kwargs):
            pred=obs*self.weight
            return dict(pi_loss=(pred-target).square().mean(),
                vf_loss=(pred+target).square().mean(),entropy=self.weight.square().mean())
    batches=[dict(obs=torch.linspace(-1,1,64).reshape(16,4)+i*.01,
        target=torch.linspace(.2,.8,64).reshape(16,4)-i*.02) for i in range(8)]
    class TinyStorage:
        def get_data_loader(self,nbatch):
            if nbatch!=8: raise RuntimeError("unexpected PPO minibatch count")
            return iter(batches)
    m1=TinyModel();m2=TinyModel();m2.load_state_dict(m1.state_dict())
    cfg=dict(ppo_nepoch=3,ppo_nbatch=8,clip_param=.2,vf_loss_coef=.5,
        ent_coef=.01,lr=3e-4,max_grad_norm=.5)
    a1=PPOAlgorithm(m1,**cfg);a2=FastAlgorithm(m2,**cfg)
    s1=a1.update(TinyStorage());s2=a2.update(TinyStorage())
    if not torch.equal(m1.weight,m2.weight):
        raise RuntimeError("fast PPO optimizer changed parameters")
    if any(abs(s1[k]-s2[k])>1e-6 for k in s1):
        raise RuntimeError("fast PPO stats differ")
    print(json.dumps(dict(status="TORCH_UNIT_PASS",
        storage_fields="exact except intentionally unused states",
        policy_state_independence="exact",ppo_parameters="exact",ppo_stats="within 1e-6")),flush=True)

def main():
    p=argparse.ArgumentParser(description="Fork-safe PPO ResNet throughput variants. Never edits the source run.")
    p.add_argument("--cpu-check",action="store_true")
    p.add_argument("--unit-check",action="store_true")
    p.add_argument("--root",type=Path)
    p.add_argument("--resume-from",type=Path,help="Existing run directory with report.json and seedN.pt")
    p.add_argument("--out",type=Path,help="New, separate output directory")
    p.add_argument("--seed",type=int,default=2701)
    p.add_argument("--mode",choices=("baseline","fast","graph","overlap"))
    p.add_argument("--updates",type=int,default=8)
    p.add_argument("--max-seconds",type=float,default=1800)
    p.add_argument("--deterministic",action="store_true",help="Use deterministic CUDA algorithms for reproducibility diagnosis")
    args=p.parse_args()
    if args.cpu_check:
        cpu_check((args.root or Path("crafter_ppo_runs/pinned_ppo_resnet")).resolve())
        return
    if args.unit_check:
        unit_check((args.root or Path("crafter_ppo_runs/pinned_ppo_resnet")).resolve())
        return
    if args.resume_from is None or args.out is None or args.mode is None:
        p.error("--resume-from, --out and --mode are required unless --cpu-check is used")
    if args.seed not in SEEDS: p.error("seed must be one of "+str(SEEDS))
    if not 1<=args.updates<=32: p.error("--updates must be 1..32 for bounded benchmark")
    if not 0<args.max_seconds<=18000: p.error("max-seconds must be <= 18000")
    source=args.resume_from.resolve();out=args.out.resolve()
    if source==out: p.error("source and output must differ; source checkpoint is immutable")
    import psutil
    for proc in psutil.process_iter(["pid","cmdline"]):
        try:
            cmd=proc.info.get("cmdline") or []
            names=[os.path.basename(x).lower() for x in cmd]
            if "crafter_ppo_resnet.py" in names and "--train" in cmd:
                raise RuntimeError("original PPO training is still running; wait for completion or stop it at a checkpoint before benchmarking")
        except (psutil.NoSuchProcess,psutil.AccessDenied):
            pass
    if not (source/"report.json").is_file() or not (source/("seed"+str(args.seed)+".pt")).is_file():
        p.error("source report/checkpoint not found; wait for an atomic checkpoint")
    if out.exists() and any(out.iterdir()): p.error("output directory is not empty; choose a fresh output directory")
    out.mkdir(parents=True,exist_ok=True)
    process_start=time.perf_counter()
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    import numpy as np
    import torch
    import gym
    import crafter
    if importlib.metadata.version("crafter")!="1.8.3": raise RuntimeError("crafter==1.8.3 required")
    if not torch.cuda.is_available() or "3090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("RTX 3090 CUDA required; no CPU fallback")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=bool(args.deterministic)
    torch.use_deterministic_algorithms(bool(args.deterministic),warn_only=False)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision("highest")
    print("DETERMINISM_CONFIG",json.dumps(dict(requested=bool(args.deterministic),algorithms=torch.are_deterministic_algorithms_enabled(),cudnn_deterministic=torch.backends.cudnn.deterministic,cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),torch=str(torch.__version__),cuda=str(torch.version.cuda),cudnn=torch.backends.cudnn.version())),flush=True)
    device=torch.device("cuda:0")
    free,total=torch.cuda.mem_get_info(device)
    if free<16*2**30: raise RuntimeError("less than 16 GiB free VRAM; do not run beside the baseline")
    cap=min(22000*2**20,free-1024*2**20)
    torch.cuda.set_per_process_memory_fraction(cap/total,device)
    source_report=json.loads((source/"report.json").read_text(encoding="utf-8"))
    key=str(args.seed)
    if key not in source_report.get("seeds",{}): raise RuntimeError("seed absent from source report")
    ckpath=source/("seed"+key+".pt")
    ck=torch.load(ckpath,map_location="cpu",weights_only=True)
    source_fp=ck["fingerprint"]
    if source_report.get("fingerprint")!=source_fp:
        raise RuntimeError("source report/checkpoint fingerprint mismatch")
    expected=dict(torch=str(torch.__version__),cuda=str(torch.version.cuda),
        crafter=importlib.metadata.version("crafter"),numpy=np.__version__,
        gym=importlib.metadata.version("gym"),gpu=torch.cuda.get_device_name(0),
        model=MODEL,algorithm=ALGO,seed_list=list(SEEDS),rollout=N*H,
        cudnn_tf32=True,matmul_precision="highest")
    for kf,v in expected.items():
        if source_fp.get(kf)!=v: raise RuntimeError("source checkpoint mismatch: "+kf)
    is_optimized_source="mode" in source_fp
    if is_optimized_source:
        if source_fp.get("mode")!=args.mode:
            raise RuntimeError("optimized checkpoint can only resume in its original mode")
        if source_fp.get("runner_kind")!="crafter_ppo_resnet_optimized_v1":
            raise RuntimeError("unsupported optimized checkpoint")
    elif source_report.get("patch_rev")!=PATCH_REV or source_report.get("source_rev")!=REV:
        raise RuntimeError("not a recognized original Crafter PPO checkpoint")
    root=out.parent/"pinned_ppo_resnet"
    bootstrap(root)
    sys.path.insert(0,str(root))
    from achievement_distillation.model.ppo import PPOModel
    from achievement_distillation.algorithm.ppo import PPOAlgorithm
    from achievement_distillation.storage import RolloutStorage
    from achievement_distillation.constant import TASKS
    if len(TASKS)!=22: raise RuntimeError("wrong task count")
    obs_space=gym.spaces.Box(0,1,shape=(3,64,64),dtype=np.float32)
    act_space=gym.spaces.Discrete(17)
    def obs_fn(frames):
        return torch.from_numpy(frames).to(device).permute(0,3,1,2).float().div_(255)
    FastStorage,FastAlgorithm=make_fast_classes(RolloutStorage,PPOAlgorithm,torch)
    model=PPOModel(obs_space,act_space,**MODEL).to(device)
    Algorithm=PPOAlgorithm if args.mode=="baseline" else FastAlgorithm
    Storage=RolloutStorage if args.mode=="baseline" else FastStorage
    algorithm=Algorithm(model,**ALGO)
    storage=Storage(H,N,obs_space,act_space,MODEL["hidsize"],device)
    model.load_state_dict(ck["model"])
    algorithm.optimizer.load_state_dict(ck["optimizer"])
    for k,v in ck["boundary"].items():
        getattr(storage,k)[0].copy_(v.to(device))
    rr=ck["record"]
    start_steps=int(rr["physical_steps"])
    start_bench_updates=len(rr["updates"]) if is_optimized_source else 0
    start_updates=len(rr["updates"]) if not is_optimized_source else int(rr.get("total_updates",len(rr["updates"])))
    source_rr=source_report["seeds"][key]
    if source_rr.get("physical_steps")==start_steps:
        rr["checkpoints"].update(source_rr.get("checkpoints",{}))
        if "random" in source_rr: rr["random"]=source_rr["random"]
        rr["checkpoint_io_s"]=max(rr.get("checkpoint_io_s",0.),source_rr.get("checkpoint_io_s",0.))
    if not is_optimized_source:
        old_updates=rr["updates"]
        baseline_tail=old_updates[-8:]
        baseline_wall=sum(x["wall_s"] for x in baseline_tail)
        rr["baseline_reference"]=dict(updates=len(baseline_tail),steps_per_s=(len(baseline_tail)*BATCH/baseline_wall if baseline_wall else None),
            wall_s=baseline_wall,source_checkpoint_steps=start_steps)
        rr["baseline_update_count"]=len(old_updates)
        rr["updates"]=[]
        rr["total_updates"]=len(old_updates)
    fingerprint=dict(runner_kind="crafter_ppo_resnet_optimized_v1",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_rev=REV,patch_rev=PATCH_REV,torch=str(torch.__version__),cuda=str(torch.version.cuda),
        crafter=importlib.metadata.version("crafter"),numpy=np.__version__,
        gym=importlib.metadata.version("gym"),gpu=torch.cuda.get_device_name(0),
        model=MODEL,algorithm=ALGO,seed_list=list(SEEDS),rollout=N*H,
        cudnn_tf32=True,matmul_precision="highest",mode=args.mode,
        cudnn_deterministic=bool(args.deterministic),deterministic_algorithms=bool(args.deterministic),
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG") if args.deterministic else None)
    if is_optimized_source and source_fp!=fingerprint:
        raise RuntimeError("optimized resume fingerprint mismatch")
    report=dict(status="initializing",mode=args.mode,deterministic=bool(args.deterministic),seed=args.seed,source_dir=str(source),
        source_checkpoint_sha256=hashlib.sha256(ckpath.read_bytes()).hexdigest(),
        start_steps=start_steps,start_updates=start_updates,requested_updates=args.updates,
        fingerprint=fingerprint,allocator_cap_mib=cap/2**20,seeds={key:rr})
    monitor=Monitor(out,args.updates*BATCH)
    monitor.start=process_start
    pool=None
    def save():
        report["elapsed_s"]=monitor.elapsed()
        if "benchmark_steps" in report:
            report["benchmark_allin_steps_per_s"]=report["benchmark_steps"]/max(report["elapsed_s"],1e-9)
        report["telemetry"]=monitor.samples[:]
        if rr["updates"]:
            import numpy as np
            wall=sum(x["wall_s"] for x in rr["updates"])
            keys=("inference_wall_s","d2h_wall_s","env_and_ipc_s","h2d_wall_s",
                "preprocess_enqueue_s","storage_enqueue_s","inference_enqueue_s",
                "env_overlap_wall_s","overlap_pipeline_wall_s","optimization_s","storage_reset_and_sync_s","bootstrap_gae_enqueue_s")
            totals={k:sum(x.get(k,0.) for x in rr["updates"]) for k in keys}
            rr["benchmark_profile"]=dict(wall_s=wall,steps_per_s=len(rr["updates"])*BATCH/wall,
                update_p50_s=float(np.percentile([x["wall_s"] for x in rr["updates"]],50)),
                update_p95_s=float(np.percentile([x["wall_s"] for x in rr["updates"]],95)),
                stage_totals_s=totals,
                peak_allocated_mib=max(x["peak_allocated_mib"] for x in rr["updates"]),
                peak_reserved_mib=max(x["peak_reserved_mib"] for x in rr["updates"]))
        atomic_json(out/"report.json",report)
    def checkpoint():
        t=time.perf_counter()
        snap,_=pool.snapshot("train")
        rr["model_state_sha256"]=state_digest(model.state_dict())
        rr["environment_snapshot_sha256"]=object_digest(snap)
        rr["trajectory_sha256"]=object_digest(dict(snapshot=snap,episodes=rr["episodes"],physical_steps=rr["physical_steps"]))
        state=dict(fingerprint=fingerprint,model=model.state_dict(),
            optimizer=algorithm.optimizer.state_dict(),
            boundary={k:getattr(storage,k)[0].detach().cpu() for k in ("obs","masks","successes","timesteps","states")},
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device),
            snapshot=snap,record=rr)
        tmp=out/("seed"+key+".tmp")
        torch.save(state,tmp);os.replace(tmp,out/("seed"+key+".pt"))
        rr["checkpoint_io_s"]=rr.get("checkpoint_io_s",0.)+time.perf_counter()-t
        save()
    try:
        monitor.phase="starting eight persistent simulator workers"
        pool=Pool(root,N)
        worlds=list(range(args.seed*100000+100,args.seed*100000+100+N))
        frames,init_t=pool.init("train",worlds,ck["snapshot"])
        if not torch.equal(storage.obs[0],obs_fn(frames)):
            raise RuntimeError("checkpoint environment replay does not match rollout boundary")
        rr["optimized_restore_steps"]=sum(len(x["actions"]) for x in ck["snapshot"])
        rr.setdefault("init_worker",[]).append(init_t)
        graph=None
        if args.mode in ("graph","overlap"):
            model.eval()
            graph=GraphForward(model,N if args.mode=="graph" else 4,device,torch)
            parity=compare_forward(model,frames,device,torch,obs_fn,
                "overlap" if args.mode=="overlap" else "graph",graph)
            report["inference_parity"]=parity
            if not parity["pass_parity"]:
                raise RuntimeError("CUDA graph / split-batch parity gate failed; inspect numeric differences and action agreement before use")
        torch.set_rng_state(ck["torch_rng"])
        torch.cuda.set_rng_state(ck["cuda_rng"],device)
        monitor.phase="seed "+key+" benchmark"
        for j in range(args.updates):
            if monitor.elapsed()>=args.max_seconds: break
            update_start=time.perf_counter()
            times={}
            model.eval()
            torch.cuda.reset_peak_memory_stats(device)
            if args.mode=="overlap":
                rollout_out_buffers=None
                for i in range(H):
                    t=time.perf_counter()
                    uniform=torch.rand_like(torch.empty((N,17),device=device))
                    uniform[uniform==1.0]=0.999
                    t0=time.perf_counter()
                    fwd_a=graph(storage.obs[i,:4])
                    out_a=sample_forward(model,fwd_a,torch,uniform[:4])
                    times["inference_enqueue_s"]=times.get("inference_enqueue_s",0.)+time.perf_counter()-t0
                    t_d2h=time.perf_counter()
                    acts_a=out_a["actions"].squeeze(-1).cpu().numpy()
                    times["d2h_wall_s"]=times.get("d2h_wall_s",0.)+time.perf_counter()-t_d2h
                    overlap_start=time.perf_counter()
                    pool.step_async_group("train",0,4,acts_a,[True]*4,True)
                    t0=time.perf_counter()
                    if rollout_out_buffers is None:
                        rollout_out_buffers={name:torch.empty((N,*value.shape[1:]),dtype=value.dtype,device=device)
                            for name,value in out_a.items()}
                    for name,value in out_a.items():
                        rollout_out_buffers[name][:4].copy_(value)
                    fwd_b=graph(storage.obs[i,4:])
                    out_b=sample_forward(model,fwd_b,torch,uniform[4:])
                    for name,value in out_b.items():
                        rollout_out_buffers[name][4:].copy_(value)
                    times["inference_enqueue_s"]=times.get("inference_enqueue_s",0.)+time.perf_counter()-t0
                    t_d2h=time.perf_counter()
                    acts_b=out_b["actions"].squeeze(-1).cpu().numpy()
                    times["d2h_wall_s"]=times.get("d2h_wall_s",0.)+time.perf_counter()-t_d2h
                    pool.step_async_group("train",4,8,acts_b,[True]*4,True)
                    fa,ra,da,sa,rows_a,za=pool.step_wait_group("train",0,4)
                    # Copy first half into rollout storage while the second CPU group may still be stepping.
                    raw_a=torch.from_numpy(fa).to(device)
                    obs_a=raw_a.permute(0,3,1,2).float().div_(255)
                    rewards_a=torch.from_numpy(ra[:,None]).to(device)
                    masks_a=torch.from_numpy((~da).astype(np.float32)[:,None]).to(device)
                    success_a=torch.from_numpy(sa).to(device)
                    storage.insert_group(0,4,obs_a,rollout_out_buffers["latents"][:4],rollout_out_buffers["actions"][:4],
                        rewards_a,masks_a,rollout_out_buffers["vpreds"][:4],rollout_out_buffers["log_probs"][:4],success_a)
                    fb,rb,db,sb,rows_b,zb=pool.step_wait_group("train",4,8)
                    raw_b=torch.from_numpy(fb).to(device)
                    obs_b=raw_b.permute(0,3,1,2).float().div_(255)
                    rewards_b=torch.from_numpy(rb[:,None]).to(device)
                    masks_b=torch.from_numpy((~db).astype(np.float32)[:,None]).to(device)
                    success_b=torch.from_numpy(sb).to(device)
                    storage.insert_group(4,8,obs_b,rollout_out_buffers["latents"][4:],rollout_out_buffers["actions"][4:],
                        rewards_b,masks_b,rollout_out_buffers["vpreds"][4:],rollout_out_buffers["log_probs"][4:],success_b)
                    storage.finish_step()
                    frames=np.concatenate((fa,fb),axis=0)
                    for row in rows_a+rows_b:
                        if row is not None:
                            row["end_step"]=rr["physical_steps"]+N
                            rr["episodes"].append(row)
                    rr["physical_steps"]+=N
                    monitor.train+=N
                    times["overlap_pipeline_wall_s"]=times.get("overlap_pipeline_wall_s",0.)+time.perf_counter()-overlap_start
                    times["worker_max_s"]=times.get("worker_max_s",0.)+max(za["worker_max_s"],zb["worker_max_s"])
                    times["worker_sum_s"]=times.get("worker_sum_s",0.)+za["worker_sum_s"]+zb["worker_sum_s"]
            else:
                for i in range(H):
                    t=time.perf_counter()
                    if args.mode=="baseline":
                        outputs=model.act(**storage.get_inputs(i))
                        torch.cuda.synchronize(device)
                    elif args.mode=="fast":
                        outputs=model.act(**storage.get_inputs(i))
                    else:
                        fwd=graph(storage.obs[i])
                        outputs=sample_forward(model,fwd,torch)
                    times["inference_wall_s"]=times.get("inference_wall_s",0.)+time.perf_counter()-t
                    t=time.perf_counter()
                    acts=outputs["actions"].squeeze(-1).cpu().numpy()
                    times["d2h_wall_s"]=times.get("d2h_wall_s",0.)+time.perf_counter()-t
                    t=time.perf_counter()
                    frames,rewards,dones,success,rows,z=pool.step("train",acts,[True]*N,True)
                    times["env_and_ipc_s"]=times.get("env_and_ipc_s",0.)+time.perf_counter()-t
                    for k,v in z.items(): times[k]=times.get(k,0.)+v
                    rr["physical_steps"]+=N;monitor.train+=N
                    for row in rows:
                        if row is not None:
                            row["end_step"]=rr["physical_steps"];rr["episodes"].append(row)
                    t=time.perf_counter()
                    raw=torch.from_numpy(frames).to(device)
                    rewards_t=torch.from_numpy(rewards[:,None]).to(device)
                    masks_t=torch.from_numpy((~dones).astype(np.float32)[:,None]).to(device)
                    successes_t=torch.from_numpy(success).to(device)
                    times["h2d_wall_s"]=times.get("h2d_wall_s",0.)+time.perf_counter()-t
                    if args.mode=="baseline": torch.cuda.synchronize(device)
                    t=time.perf_counter()
                    obs_t=raw.permute(0,3,1,2).float().div_(255)
                    if args.mode=="baseline":
                        torch.cuda.synchronize(device)
                    times["preprocess_enqueue_s"]=times.get("preprocess_enqueue_s",0.)+time.perf_counter()-t
                    t=time.perf_counter()
                    storage.insert(obs=obs_t,latents=outputs["latents"],actions=outputs["actions"],
                        rewards=rewards_t,masks=masks_t,vpreds=outputs["vpreds"],
                        log_probs=outputs["log_probs"],successes=successes_t,model=model)
                    if args.mode=="baseline": torch.cuda.synchronize(device)
                    times["storage_enqueue_s"]=times.get("storage_enqueue_s",0.)+time.perf_counter()-t
            t=time.perf_counter()
            with torch.no_grad():
                if args.mode=="graph":
                    last=graph(storage.obs[-1])
                    storage.vpreds[-1].copy_(model.vf_head.denormalize(last["vpreds"]))
                elif args.mode=="overlap":
                    last_a=graph(storage.obs[-1,:4])
                    value_a=last_a["vpreds"].clone()
                    last_b=graph(storage.obs[-1,4:])
                    storage.vpreds[-1].copy_(model.vf_head.denormalize(torch.cat((value_a,last_b["vpreds"]),dim=0)))
                else:
                    storage.vpreds[-1].copy_(model.act(**storage.get_inputs(-1))["vpreds"])
                storage.compute_returns(.95,.65)
            if args.mode=="baseline": torch.cuda.synchronize(device)
            if args.mode=="graph":
                torch.rand_like(last["pi_logits"])
            elif args.mode=="overlap":
                torch.rand_like(torch.empty((N,17),device=device))
            times["bootstrap_gae_enqueue_s"]=time.perf_counter()-t
            monitor.phase="seed "+key+" PPO optimizer"
            t=time.perf_counter()
            stats=algorithm.update(storage)
            if args.mode=="baseline": torch.cuda.synchronize(device)
            times["optimization_s"]=time.perf_counter()-t
            t=time.perf_counter()
            storage.reset()
            torch.cuda.synchronize(device)
            times["storage_reset_and_sync_s"]=time.perf_counter()-t
            times["wall_s"]=time.perf_counter()-update_start
            times.update(stats={k:float(v) for k,v in stats.items()},
                steps=rr["physical_steps"],total_updates=rr.get("total_updates",start_updates)+j+1,
                peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20)
            rr["updates"].append(times)
            rr["total_updates"]=int(times["total_updates"])
            monitor.train_s+=times["wall_s"]
            print("mode",args.mode,"update",j+1,"total_update",rr["total_updates"],
                "steps",rr["physical_steps"],"steps/s",round(BATCH/times["wall_s"],2),
                "stages",json.dumps(times),flush=True)
            if (j+1)%8==0 or j+1==args.updates:
                checkpoint()
            monitor.phase="seed "+key+" benchmark"
        report["status"]="BENCH_COMPLETE" if len(rr["updates"])-start_bench_updates>=args.updates else "PARTIAL_BUDGET"
        report["end_steps"]=rr["physical_steps"]
        report["benchmark_steps"]=rr["physical_steps"]-start_steps
        report["benchmark_updates"]=len(rr["updates"])-start_bench_updates
        new_updates=rr["updates"][start_bench_updates:]
        report["benchmark_update_only_steps_per_s"]=report["benchmark_steps"]/max(1e-9,sum(x["wall_s"] for x in new_updates))
        save()
    except BaseException as e:
        report["status"]="ERROR_OR_INTERRUPT"
        report["error"]=repr(e)
        raise
    finally:
        if pool: pool.close()
        monitor.close()
        save()
        print(report["status"],"report:",out/"report.json",flush=True)


if __name__=="__main__":
    mp.freeze_support()
    main()
