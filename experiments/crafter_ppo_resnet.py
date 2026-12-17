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
    verified(root/"ppo.yaml", UP+"configs/ppo.yaml", "6e3faf3a8ea030ed39f5813cfb9e802c48ac4")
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
    import tempfile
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

def main():
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--smoke",action="store_true")
    modes.add_argument("--train",action="store_true")
    modes.add_argument("--cpu-check",action="store_true")
    p.add_argument("--smoke-report",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--max-seconds",type=float,default=18000)
    args=p.parse_args()
    if not 0<args.max_seconds<=18000: p.error("budget must be 0 < seconds <= 18000")
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
    if args.cpu_check:
        cpu_check((args.out or Path("crafter_ppo_runs/pinned_ppo_resnet")).resolve())
        return
    smoke=not args.train
    out=(args.out or Path("crafter_ppo_runs")/(datetime.datetime.now().strftime("%Y%m%d_%H%M%S")+("_smoke" if smoke else "_train"))).resolve()
    out.mkdir(parents=True,exist_ok=True)
    if smoke and (out/"report.json").exists(): p.error("smoke requires a fresh output directory")
    old=json.loads((out/"report.json").read_text(encoding="utf-8")) if (out/"report.json").exists() else None
    hb=json.loads((out/"heartbeat.json").read_text(encoding="utf-8")) if (out/"heartbeat.json").exists() else {}
    prior=max((old or {}).get("elapsed_s",0.),hb.get("elapsed_s",0.))
    prior_telemetry=(old or {}).get("telemetry",[])
    if args.train and not old and not args.smoke_report: p.error("--train requires --smoke-report from this runner")
    mon=Monitor(out,BATCH*(1 if smoke else UPDATES*len(SEEDS)),prior)
    pool=None
    report=old or dict(status="initializing",smoke=smoke,source_rev=REV,patch_rev=PATCH_REV,seeds={},budget_seconds=args.max_seconds)
    compatible=old is None
    prior_eval=max(report.get("eval_steps_total",0),hb.get("eval_steps_total",hb.get("eval_steps",0)))
    previous_steps=max(sum(r.get("physical_steps",0) for r in report["seeds"].values()),hb.get("train_steps",0))
    rolled_back=0
    def save():
        report["elapsed_s"]=mon.elapsed()
        report["telemetry"]=prior_telemetry+mon.samples[:]
        report["eval_steps_total"]=prior_eval+mon.ev
        for rr in report["seeds"].values(): rr["profile"]=summarize_profile(rr)
        atomic_json(out/"report.json",report)
    def expired(): return mon.elapsed()>=args.max_seconds
    try:
        import numpy as np
        import torch
        import gym
        import crafter
        if importlib.metadata.version("crafter")!="1.8.3": raise RuntimeError("crafter==1.8.3 required")
        if not torch.cuda.is_available() or "3090" not in torch.cuda.get_device_name(0):
            raise RuntimeError("RTX 3090 CUDA required; no CPU fallback")
        torch.set_num_threads(1)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.allow_tf32=True
        torch.set_float32_matmul_precision("highest")
        device=torch.device("cuda:0")
        free,total=torch.cuda.mem_get_info(device)
        if free<16*2**30: raise RuntimeError("less than 16 GiB free VRAM; close other GPU jobs")
        cap=min(22000*2**20,free-1024*2**20)
        torch.cuda.set_per_process_memory_fraction(cap/total,device)
        root=out.parent/"pinned_ppo_resnet"
        mon.phase="verifying upstream source";bootstrap(root)
        sys.path.insert(0,str(root))
        from achievement_distillation.model.ppo import PPOModel
        from achievement_distillation.algorithm.ppo import PPOAlgorithm
        from achievement_distillation.storage import RolloutStorage
        from achievement_distillation.constant import TASKS
        if len(TASKS)!=22: raise RuntimeError("wrong task count")
        fingerprint=dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            torch=str(torch.__version__),cuda=str(torch.version.cuda),crafter=importlib.metadata.version("crafter"),
            numpy=np.__version__,gym=importlib.metadata.version("gym"),gpu=torch.cuda.get_device_name(0),
            model=MODEL,algorithm=ALGO,seed_list=list(SEEDS),rollout=N*H,cudnn_tf32=True,matmul_precision="highest")
        if old is not None:
            if old.get("fingerprint")!=fingerprint or old.get("smoke")!=smoke:
                raise RuntimeError("resume fingerprint mismatch; use new directory")
            compatible=True
            report.setdefault("previous_attempts",[]).append(dict(elapsed_s=prior,status=old["status"]))
        if not smoke and "smoke_evidence" not in report:
            check=json.loads(args.smoke_report.read_text(encoding="utf-8"))
            if check.get("status")!="SMOKE_PASS" or check.get("fingerprint")!=fingerprint:
                raise RuntimeError("smoke gate missing or fingerprint mismatch")
            report["smoke_evidence"]=dict(report_sha256=hashlib.sha256(args.smoke_report.read_bytes()).hexdigest(),
                elapsed_s=check["elapsed_s"],profile=check["seeds"]["2699"]["profile"],
                parity=check["parity"],physical_steps=check["seeds"]["2699"]["physical_steps"])
        report.update(status="running",fingerprint=fingerprint,allocator_cap_mib=cap/2**20)
        save()
        obs_space=gym.spaces.Box(0,1,shape=(3,64,64),dtype=np.float32)
        act_space=gym.spaces.Discrete(17)
        def obs(frames): return torch.from_numpy(frames).to(device).permute(0,3,1,2).float().div_(255)
        def sync(): torch.cuda.synchronize(device)
        def finite(model):
            return bool(torch.stack([torch.isfinite(x).all() for x in model.parameters()]).all())
        def timing(t, key, begin): t[key]=t.get(key,0.)+time.perf_counter()-begin
        def addworker(t,z):
            for k,v in z.items(): t[k]=t.get(k,0.)+v
        def checkpoint(path,model,algorithm,storage,rr):
            t=time.perf_counter();snap,_=pool.snapshot("train")
            ck=dict(fingerprint=fingerprint,model=model.state_dict(),optimizer=algorithm.optimizer.state_dict(),
                boundary={k:getattr(storage,k)[0].detach().cpu() for k in ("obs","masks","successes","timesteps","states")},
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device),
                snapshot=snap,record=rr)
            tmp=path.with_suffix(".tmp");torch.save(ck,tmp);os.replace(tmp,path)
            rr["checkpoint_io_s"]=rr.get("checkpoint_io_s",0.)+time.perf_counter()-t
            save()
        def evaluate(model,seed,random_only=False):
            begin=time.perf_counter()
            worlds=list(range(1700000000+seed*1000,1700000000+seed*1000+64))
            frames,_=pool.init("eval",worlds)
            rng=[np.random.default_rng(s+719) for s in worlds]
            active=np.ones(len(worlds),bool);rows=[]
            if model is not None: model.eval()
            try:
                while active.any():
                    if expired(): return None
                    u=np.array([r.random() for r in rng],np.float32)
                    if random_only: acts=np.minimum((u*17).astype(int),16)
                    else:
                        with torch.no_grad():
                            logits=model.forward(obs(frames))["pi_logits"]
                            acts=(torch.from_numpy(u).to(device)[:,None]>=logits.exp().cumsum(-1)).sum(-1).clamp_max(16).cpu().numpy()
                    count=int(active.sum())
                    frames,_,done,_,r,_=pool.step("eval",acts,active,False)
                    rows.extend(x for x in r if x is not None);active &= ~done;mon.ev+=count
                return dict(metrics=metrics(rows,TASKS),rows=rows,seconds=time.perf_counter()-begin)
            finally: pool.drop("eval")
        mon.phase="starting eight persistent simulator workers";t=time.perf_counter()
        pool=Pool(root,N);report["pool_start_s"]=time.perf_counter()-t
        if smoke:
            mon.phase="deterministic simulator parity"
            report["parity"]=parity_test(pool,root)
            save()
        for seed in ((2699,) if smoke else SEEDS):
            if expired(): break
            key=str(seed);ckpath=out/("seed"+key+".pt")
            if report["seeds"].get(key,{}).get("complete"): continue
            mon.phase="seed "+key+" initialization";t=time.perf_counter()
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            model=PPOModel(obs_space,act_space,**MODEL).to(device)
            algorithm=PPOAlgorithm(model,**ALGO)
            storage=RolloutStorage(H,N,obs_space,act_space,MODEL["hidsize"],device)
            rr=dict(updates=[],episodes=[],checkpoints={},complete=False,physical_steps=0)
            resume=None
            if ckpath.exists():
                ck=torch.load(ckpath,map_location="cpu",weights_only=True)
                if ck["fingerprint"]!=fingerprint: raise RuntimeError("checkpoint fingerprint mismatch")
                model.load_state_dict(ck["model"]);algorithm.optimizer.load_state_dict(ck["optimizer"])
                for k,v in ck["boundary"].items(): getattr(storage,k)[0].copy_(v.to(device))
                torch.set_rng_state(ck["torch_rng"]);torch.cuda.set_rng_state(ck["cuda_rng"],device)
                rr=ck["record"];resume=ck["snapshot"]
                # Evaluations persisted after the checkpoint are deterministic and may be reused.
                prev=report["seeds"].get(key,{})
                if prev.get("physical_steps")==rr["physical_steps"]:
                    rr["checkpoints"].update(prev.get("checkpoints",{}))
                    if "random" in prev: rr["random"]=prev["random"]
                    rr["checkpoint_io_s"]=max(rr.get("checkpoint_io_s",0.),prev.get("checkpoint_io_s",0.))
                rr["restore_steps"]=rr.get("restore_steps",0)+sum(len(s["actions"]) for s in resume)
                del ck
            worlds=list(range(seed*100000+100,seed*100000+100+N))
            frames,init_t=pool.init("train",worlds,resume)
            if resume is None: storage.obs[0].copy_(obs(frames))
            elif not torch.equal(storage.obs[0],obs(frames)): raise RuntimeError("restored storage mismatch")
            sync();rr["initialization_s"]=rr.get("initialization_s",0.)+time.perf_counter()-t
            rr.setdefault("init_worker",[]).append(init_t)
            report["seeds"][key]=rr
            mon.train=sum(v["physical_steps"] for v in report["seeds"].values())
            if old is not None and not rolled_back:
                rolled_back=max(0,previous_steps-mon.train)
                report["discarded_training_steps_lower_bound"]=report.get("discarded_training_steps_lower_bound",0)+rolled_back
            mon.train_s=sum(z["wall_s"] for v in report["seeds"].values() for z in v["updates"])
            # Resume an interrupted milestone evaluation before any new update.
            def milestones():
                if smoke: return True
                for b in BUDGETS:
                    if rr["physical_steps"]>=b and str(b) not in rr["checkpoints"]:
                        mon.phase="seed "+key+" frozen evaluation "+str(b)
                        result=evaluate(model,seed)
                        if result is None: return False
                        rr["checkpoints"][str(b)]=dict(actual_steps=rr["physical_steps"],
                            training=metrics(rr["episodes"],TASKS,b),evaluation=result)
                        save()
                return True
            if not milestones():
                pool.drop("train");break
            limit=1 if smoke else UPDATES
            while len(rr["updates"])<limit and not expired():
                mon.phase="seed "+key+" rollout "+str(len(rr["updates"])+1)
                u0=time.perf_counter();times={};model.eval()
                torch.cuda.reset_peak_memory_stats(device)
                before=next(model.parameters()).detach().clone() if smoke else None
                for i in range(H):
                    t=time.perf_counter()
                    outputs=model.act(**storage.get_inputs(i));sync()
                    timing(times,"inference_s",t)
                    t=time.perf_counter();acts=outputs["actions"].squeeze(-1).cpu().numpy()
                    timing(times,"d2h_s",t)
                    t=time.perf_counter()
                    frames,rewards,dones,success,rows,z=pool.step("train",acts,[True]*N,True)
                    timing(times,"env_and_ipc_s",t);addworker(times,z)
                    rr["physical_steps"]+=N;mon.train+=N
                    for row in rows:
                        if row is not None:
                            row["end_step"]=rr["physical_steps"];rr["episodes"].append(row)
                    t=time.perf_counter()
                    raw=torch.from_numpy(frames).to(device)
                    outputs.update(rewards=torch.from_numpy(rewards[:,None]).to(device),
                        masks=torch.from_numpy((~dones).astype(np.float32)[:,None]).to(device),
                        successes=torch.from_numpy(success).to(device))
                    sync();timing(times,"h2d_s",t)
                    t=time.perf_counter();outputs["obs"]=raw.permute(0,3,1,2).float().div_(255)
                    sync();timing(times,"preprocess_s",t)
                    t=time.perf_counter();storage.insert(**outputs,model=model);sync()
                    timing(times,"storage_s",t)
                t=time.perf_counter()
                storage.vpreds[-1].copy_(model.act(**storage.get_inputs(-1))["vpreds"])
                storage.compute_returns(.95,.65);sync();timing(times,"bootstrap_and_gae_s",t)
                mon.phase="seed "+key+" PPO optimizer"
                t=time.perf_counter();stats=algorithm.update(storage);sync();timing(times,"optimization_s",t)
                if not all(math.isfinite(float(x)) for x in stats.values()) or not finite(model):
                    raise RuntimeError("nonfinite PPO update")
                if smoke:
                    if torch.equal(before,next(model.parameters())): raise RuntimeError("parameter unchanged")
                    grads=[x.grad for x in model.parameters() if x.grad is not None]
                    if not grads or not bool(torch.stack([torch.isfinite(x).all() for x in grads]).all()):
                        raise RuntimeError("invalid gradients")
                    report["optimizer_smoke"]="pass"
                storage.reset();sync()
                times["wall_s"]=time.perf_counter()-u0
                times.update(stats={k:float(v) for k,v in stats.items()},steps=rr["physical_steps"],
                    peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20)
                rr["updates"].append(times);mon.train_s+=times["wall_s"]
                print("update",len(rr["updates"]),"steps",rr["physical_steps"],"steps/s",round(BATCH/times["wall_s"],2),
                    "stages",json.dumps(times),flush=True)
                hit=any(rr["physical_steps"]>=b and str(b) not in rr["checkpoints"] for b in BUDGETS)
                if smoke or hit or len(rr["updates"])%8==0 or len(rr["updates"])==limit or expired():
                    checkpoint(ckpath,model,algorithm,storage,rr)
                if not milestones(): break
            if len(rr["updates"])==limit and (smoke or len(rr["checkpoints"])==len(BUDGETS)):
                if not smoke and "random" not in rr:
                    mon.phase="seed "+key+" matched random evaluation"
                    result=evaluate(None,seed,True)
                    if result is not None: rr["random"]=result
                rr["complete"]=smoke or "random" in rr
            save();pool.drop("train")
            del model,algorithm,storage
            torch.cuda.empty_cache()
            if not rr["complete"]: break
        if smoke:
            report["status"]="SMOKE_PASS" if report["seeds"].get("2699",{}).get("complete") else "INCOMPLETE"
        else:
            complete=[report["seeds"].get(str(s),{}) for s in SEEDS]
            if all(x.get("complete") for x in complete):
                final=[x["checkpoints"]["1000000"] for x in complete]
                scores=[x["training"]["score"] for x in final]
                pickaxe=[x["training"]["success_rates"]["make_wood_pickaxe"] for x in final]
                paired=[x["evaluation"]["metrics"]["score"]-r["random"]["metrics"]["score"] for x,r in zip(final,complete)]
                report["gate"]=dict(scores=scores,mean=sum(scores)/3,wood_pickaxe_pct=pickaxe,
                    frozen_vs_random=paired,pass_gate=sum(scores)/3>=8 and min(scores)>=6 and
                    min(pickaxe)>=20 and min(paired)>0 and max(scores)<95)
                report["status"]="QUALIFIED" if report["gate"]["pass_gate"] else "NO_GO_BASELINE"
            else: report["status"]="PARTIAL_BUDGET"
    except BaseException as e:
        if compatible:
            report["status"]="ERROR_OR_INTERRUPT";report["error"]=repr(e)
        raise
    finally:
        if pool: pool.close()
        mon.close()
        if compatible: save()
        print(report["status"],"report:",out/"report.json",flush=True)

if __name__=="__main__":
    mp.freeze_support()
    main()
