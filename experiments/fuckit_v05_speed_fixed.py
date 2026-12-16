"""Crafter 1.8.3 deterministic throughput qualification; no training.
Runtime-only stable creature ordering, applied independently in every process.
References: https://github.com/danijar/crafter/issues/31 and /issues/36.
"""
import argparse
import datetime as dt
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback


def patch_crafter():
    import crafter
    import functools
    import inspect
    from importlib.metadata import version
    if version('crafter') != '1.8.3':
        raise RuntimeError('Expected crafter==1.8.3; refuse to patch other versions')
    cls = crafter.Env
    old = cls._balance_object
    if getattr(old, '_fuckit_stable_order', False):
        return
    if list(inspect.signature(old).parameters)[:3] != ['self', 'chunk', 'objs']:
        raise RuntimeError('Unexpected Crafter _balance_object signature')
    @functools.wraps(old)
    def stable(self, chunk, objs, *args, **kwargs):
        # Positions of live objects are unique in World._obj_map. Sort on each
        # invocation, preserving changes to the underlying set between species.
        ordered = sorted(objs, key=lambda o: (int(o.pos[0]), int(o.pos[1])))
        return old(self, chunk, ordered, *args, **kwargs)
    stable._fuckit_stable_order = True
    cls._balance_object = stable


def make_envs(seeds):
    import crafter
    import numpy as np
    patch_crafter()
    envs = [crafter.Env(seed=int(s), length=512) for s in seeds]
    return envs, np.stack([e.reset() for e in envs])


def step_envs(envs, acts):
    import numpy as np
    frames, rewards, dones = [], [], []
    for e, a in zip(envs, acts):
        obs, r, done, _ = e.step(int(a))
        if done:
            obs = e.reset()
        frames.append(obs); rewards.append(r); dones.append(done)
    return np.stack(frames), np.asarray(rewards, dtype=np.float32), np.asarray(dones, dtype=np.bool_)


def worker(conn, seeds):
    try:
        envs, frames = make_envs(seeds)
        conn.send(('ok', frames))
        while True:
            actions = conn.recv()
            if actions is None:
                return
            conn.send(('ok', step_envs(envs, actions)))
    except EOFError:
        pass
    except Exception:
        try: conn.send(('error', traceback.format_exc()))
        except Exception: pass
    finally:
        conn.close()


def recv(c, timeout=90):
    if not c.poll(timeout):
        raise TimeoutError('Simulator worker did not respond')
    status, data = c.recv()
    if status != 'ok':
        raise RuntimeError(data)
    return data


def run(nworkers, seeds, net, ticks, torch, np, psutil, gpu_info):
    started = time.perf_counter()
    ctx = mp.get_context('spawn')
    procs, conns, slices = [], [], []
    telemetry = []
    device = torch.device('cuda:0')
    n = len(seeds)
    phase = 'startup'
    try:
        if nworkers == 0:
            envs, frames = make_envs(seeds)
        else:
            for i, ids in enumerate(np.array_split(np.arange(n), nworkers)):
                a,b = ctx.Pipe()
                p = ctx.Process(target=worker, args=(b, [seeds[j] for j in ids]))
                p.start(); b.close(); procs.append(p); conns.append(a); slices.append(ids)
                print(f'  started worker {i+1}/{nworkers} elapsed={time.perf_counter()-started:.1f}s', flush=True)
            frames = np.concatenate([recv(c) for c in conns])
        # Same per-world random uniforms for all configurations.
        rng = np.random.default_rng(90771)
        uniforms = rng.random((ticks, n), dtype=np.float32)
        state = net.initial(n, device)
        pa = torch.zeros(n, dtype=torch.long, device=device)
        pr = torch.zeros(n, device=device)
        reset = torch.ones(n, dtype=torch.bool, device=device)
        # Warm GPU kernels without touching environment or persistent state.
        with torch.inference_mode():
            net.tick(torch.as_tensor(frames, device=device), pa, pr, state, reset)
        torch.cuda.synchronize()
        setup = time.perf_counter()-started
        start = time.perf_counter(); last = start
        psutil.cpu_percent(None)
        proc = psutil.Process(); proc.cpu_percent(None)
        for p in proc.children(recursive=True):
            try: p.cpu_percent(None)
            except psutil.Error: pass
        digest = hashlib.sha256(); digest.update(frames.tobytes())
        trace = [{'initial_obs': hashlib.sha256(frames.tobytes()).hexdigest()}]
        policy_s = env_s = 0.0
        phase = 'rollout'
        with torch.inference_mode():
            for t in range(ticks):
                a = time.perf_counter()
                logits, _, state = net.tick(torch.as_tensor(frames, device=device), pa, pr, state, reset)
                u = torch.as_tensor(uniforms[t], device=device)
                acts = (u[:,None] >= logits.softmax(-1).cumsum(-1)).sum(-1).clamp_max(logits.shape[-1]-1)
                actions = acts.cpu().numpy()  # required synchronization before CPU simulation
                policy_s += time.perf_counter()-a
                a = time.perf_counter()
                if nworkers == 0:
                    frames, r, d = step_envs(envs, actions)
                else:
                    for c, ids in zip(conns, slices): c.send(actions[ids])
                    out = [recv(c, timeout=30) for c in conns]
                    frames, r, d = (np.concatenate([x[i] for x in out]) for i in range(3))
                env_s += time.perf_counter()-a
                entry = {}
                for name, x in zip(('action', 'obs', 'reward', 'done'), (actions, frames, r, d)):
                    raw = x.tobytes()
                    digest.update(raw)
                    entry[name] = hashlib.sha256(raw).hexdigest()
                trace.append(entry)
                pa = acts; pr = torch.as_tensor(r, device=device); reset = torch.as_tensor(d, device=device)
                now = time.perf_counter()
                if now-last >= 5 or t+1 == ticks:
                    elapsed = now-start; rate = (t+1)*n/max(elapsed, 1e-9)
                    ram = psutil.virtual_memory()
                    s = dict(tick=t+1, elapsed_s=elapsed, eta_s=elapsed*(ticks-t-1)/(t+1), steps_per_s=rate, cpu_pct=psutil.cpu_percent(None), ram_pct=ram.percent, gpu=gpu_info(), torch_mib=torch.cuda.memory_allocated()/2**20)
                    telemetry.append(s)
                    print(f'workers={nworkers} ticks={t+1}/{ticks} elapsed={elapsed:.1f}s ETA={s["eta_s"]:.1f}s steps/s={rate:.1f} CPU={s["cpu_pct"]:.0f}% RAM={ram.percent:.0f}% {s["gpu"]} torch={s["torch_mib"]:.0f} MiB', flush=True)
                    last = time.perf_counter()
        torch.cuda.synchronize()
        duration = time.perf_counter()-start
        return dict(workers=nworkers, setup_s=setup, rollout_s=duration, end_to_end_s=setup+duration, steps_per_s=ticks*n/duration, policy_s=policy_s, env_ipc_s=env_s, digest=digest.hexdigest(), trace=trace, telemetry=telemetry)
    except Exception as e:
        return dict(workers=nworkers, error=f'{phase}: {e}', elapsed_s=time.perf_counter()-started)
    finally:
        for c in conns:
            try: c.send(None)
            except (OSError, EOFError): pass
        for p in procs:
            p.join(2)
            if p.is_alive(): p.terminate(); p.join(2)
        for c in conns: c.close()


def main():
    # Keep CPU BLAS threads from oversubscribing one another inside workers.
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'
    import numpy as np
    import psutil
    import torch
    from fuckit_v05_crafter import Brain
    from fuckit_v05_validate import gpu_info
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worlds', type=int, default=32)
    p.add_argument('--ticks', type=int, default=160)
    p.add_argument('--checkpoint', type=Path, default=Path('fuckit_v05_runs/20261216_080920_crafter/plastic.pt'))
    args = p.parse_args()
    if args.worlds<1 or args.ticks<1: p.error('Positive counts required')
    if not torch.cuda.is_available() or '3090' not in torch.cuda.get_device_name(0): raise SystemExit('RTX 3090 CUDA required')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    net = Brain(True).cuda(); net.load_state_dict(torch.load(args.checkpoint, map_location='cuda:0', weights_only=True)['model']); net.eval()
    cpu = os.cpu_count() or 1
    configs = [0,0] + sorted(set(min(x,args.worlds,cpu) for x in (2,4,8,12,16)))
    seeds = [1_420_000_000+i for i in range(args.worlds)]
    print('Runtime-only stable creature ordering; duplicate serial run checks reproducibility. No files in site-packages modified.', flush=True)
    print(f'{torch.cuda.get_device_name(0)} | CPU logical={cpu} | frozen policy | worlds={args.worlds} ticks={args.ticks} | workers={configs}', flush=True)
    out = Path('fuckit_v05_runs')/dt.datetime.now().strftime('%Y%m%d_%H%M%S_speed_fixed'); out.mkdir(parents=True)
    results=[]; reference=None; reference_trace=None; serial_parity=False
    for w in configs:
        if w and psutil.virtual_memory().available < 3*2**30:
            print('STOP: less than 3 GiB available RAM', flush=True); break
        print(f'CONFIG {w} workers (0=serial)', flush=True)
        row=run(w,seeds,net,args.ticks,torch,np,psutil,gpu_info)
        if 'error' not in row:
            if reference is None and w == 0:
                reference=row['digest']; reference_trace=row['trace']
            row['trace_equal'] = reference is not None and row['digest']==reference
            if w==0 and results:
                serial_parity = row['trace_equal']
            if not row['trace_equal'] and reference_trace is not None:
                for i, (a,b) in enumerate(zip(reference_trace,row['trace'])):
                    if a!=b:
                        row['first_mismatch'] = {'tick':i,'fields':[k for k in a if a[k]!=b.get(k)]}
                        break
            if results and 'steps_per_s' in results[0]: row['speedup']=row['steps_per_s']/results[0]['steps_per_s']
        results.append(row)
        (out/'report.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
        print(json.dumps({k:v for k,v in row.items() if k not in ('telemetry','digest','trace')}),flush=True)
    valid=[r for r in results if serial_parity and r.get('trace_equal')]
    print('SERIAL REPEAT PARITY:',serial_parity,flush=True)
    if valid:
        best=max(valid,key=lambda r:r['steps_per_s'])
        print(f'BEST PARITY-PASS workers={best["workers"]} speed={best["steps_per_s"]:.1f} steps/s; includes IPC, excludes startup. Startup reported separately.',flush=True)
        best_e2e=min(valid,key=lambda r:r['end_to_end_s'])
        print(f'BEST INCLUDING STARTUP workers={best_e2e["workers"]} time={best_e2e["end_to_end_s"]:.2f}s',flush=True)
    else: print('NO PARITY-PASS CONFIGURATION',flush=True)
    print('Report:',out/'report.json',flush=True)


if __name__ == '__main__':
    mp.freeze_support()
    main()
