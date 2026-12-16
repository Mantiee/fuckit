"""Independent paired training replications of the Crafter pilot.
Requires fuckit_v05_crafter.py and fuckit_v05_validate.py alongside this file.
Native Windows RTX 3090 CUDA; unchanged CPU simulator and PPO architecture.
"""
import argparse
import datetime as dt
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import torch
import crafter
from fuckit_v05_crafter import Learner
from fuckit_v05_validate import evaluate, gpu_info, format_time, psutil


class Telemetry:
    def __init__(self, total_train, total_eval):
        self.start = time.perf_counter()
        self.total_train, self.total_eval = total_train, total_eval
        self.train_done = self.eval_done = self.done = self.ticks = 0
        self.train_time = self.eval_time = 0.0
        self.phase = 'initializing'
        self.live = 0
        self.samples = []
        self.stop = threading.Event()
        self.proc = psutil.Process() if psutil else None
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()

    def _loop(self):
        if psutil:
            psutil.cpu_percent(None)
            self.proc.cpu_percent(None)
        while not self.stop.is_set():
            elapsed = time.perf_counter() - self.start
            td, ed = self.train_done, self.done
            # Forecast based on actual completed units; unknown stages are explicitly omitted.
            remaining = 0.0
            unknown = False
            for count, total, spent in ((td, self.total_train, self.train_time), (ed, self.total_eval, self.eval_time)):
                if count < total:
                    if count and spent:
                        remaining += (total-count)*spent/count
                    else:
                        unknown = True
            eta = format_time(remaining) + (' + unmeasured stages' if unknown else '')
            cpu = 'CPU/RAM unavailable'
            if psutil:
                cpu = (f'CPU {psutil.cpu_percent(None):.0f}% process {self.proc.cpu_percent(None):.0f}% '
                       f'RAM {psutil.virtual_memory().percent:.0f}% RSS {self.proc.memory_info().rss/2**20:.0f} MiB')
            gpu = gpu_info()
            row = dict(phase=self.phase, elapsed_s=elapsed, train_updates=td, eval_episodes=ed,
                       evaluation_steps=self.ticks, active_worlds=self.live, cpu_ram=cpu, gpu=gpu,
                       eta_measured_s=remaining, eta_has_unknown_stages=unknown)
            self.samples.append(row)
            print(f'[{self.phase}] train {td}/{self.total_train} ({100*td/self.total_train:.1f}%) | '
                  f'eval {ed}/{self.total_eval} ({100*ed/self.total_eval:.1f}%) | '
                  f'elapsed={format_time(elapsed)} ETA={eta} eval steps={self.ticks} | {cpu} | {gpu}', flush=True)
            self.stop.wait(5)

    def log(self, name, live, force=False):
        # Adapter for the existing frozen validation evaluator. No extra inference.
        self.live = live

    def close(self):
        self.stop.set()
        self.worker.join(timeout=5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    p.add_argument('--rounds', type=int, default=24)
    p.add_argument('--episodes', type=int, default=16)
    p.add_argument('--max-seconds', type=float, default=900)
    args = p.parse_args()
    if min(args.rounds, args.episodes, args.max_seconds) <= 0 or len(set(args.seeds)) != len(args.seeds) or any(s < 1 or s > 10000 for s in args.seeds):
        p.error('Positive counts and distinct seeds in 1..10000 required')
    if not torch.cuda.is_available() or '3090' not in torch.cuda.get_device_name(0):
        raise SystemExit('RTX 3090 CUDA required. No CPU training fallback.')
    device = torch.device('cuda:0')
    torch.set_float32_matmul_precision('high')
    cfg = SimpleNamespace(envs=8, horizon=32, epochs=2, life=512)
    out = Path('fuckit_v05_runs') / dt.datetime.now().strftime('%Y%m%d_%H%M%S_replicate')
    out.mkdir(parents=True, exist_ok=False)
    print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda, flush=True)
    print(f'REPLICATION: seeds={args.seeds}; {args.rounds*cfg.envs*cfg.horizon} training interactions/arm/seed; {args.episodes} fresh worlds/arm/seed; unchanged architecture.', flush=True)
    report = dict(args=vars(args), training_config=vars(cfg), seeds={}, comparisons={}, status='running',
                  limitations='Small independent replication, not leaderboard protocol. Soft time budget checked between paired updates and evaluation arms. CPU simulator unchanged.')
    monitor = Telemetry(len(args.seeds)*args.rounds*2, len(args.seeds)*args.episodes*4)
    def save():
        report['telemetry'] = list(monitor.samples)
        report['elapsed_s'] = time.perf_counter()-monitor.start
        temp = out/'report.tmp'
        temp.write_text(json.dumps(report, indent=2), encoding='utf-8')
        temp.replace(out/'report.json')
    def expired():
        return time.perf_counter()-monitor.start >= args.max_seconds
    try:
        for seed in args.seeds:
            if expired(): break
            monitor.phase = f'seed {seed} initialization'
            learners = {name:Learner(crafter, plastic, seed, cfg, device) for name,plastic in [('recurrent',False),('plastic',True)]}
            rr = dict(rounds=0, training={}, evaluation={})
            report['seeds'][str(seed)] = rr
            for i in range(args.rounds):
                if expired(): break
                order = ('recurrent','plastic') if i%2==0 else ('plastic','recurrent')
                for name in order:
                    monitor.phase = f'seed {seed} round {i+1}/{args.rounds} {name}'
                    # Exactly the original pilot's matched sampling seed schedule.
                    torch.manual_seed(seed*1000000+1000+i)
                    t0 = time.perf_counter()
                    r,loss = learners[name].update()
                    elapsed = time.perf_counter()-t0
                    monitor.train_time += elapsed
                    monitor.train_done += 1
                    print(f'{monitor.phase}: steps={learners[name].steps} reward/step={r:.4f} loss={loss:.4f} update={elapsed:.2f}s steps/s={cfg.envs*cfg.horizon/max(elapsed,1e-9):.1f} torch={torch.cuda.memory_allocated()/2**20:.0f} MiB',flush=True)
                rr['rounds'] += 1
            for name,l in learners.items():
                rr['training'][name] = dict(steps=l.steps, seconds=l.seconds, completed_lives=len(l.world.completed))
                torch.save(dict(model=l.net.state_dict(),optimizer=l.opt.state_dict(),args=dict(vars(cfg),seed=seed,rounds=rr['rounds']),plastic=l.net.plastic),out/f'seed{seed}_{name}.pt')
                l.net.eval()
            save()
            if rr['rounds'] != args.rounds:
                print(f'SOFT_LIMIT: seed {seed} incomplete; not included in comparison',flush=True)
                break
            # New worlds, disjoint from both previous pilot and validation.
            worlds = list(range(1_200_000_000+seed*10000,1_200_000_000+seed*10000+args.episodes))
            arms = [('random',None,False),('recurrent',learners['recurrent'].net,False),('plastic',learners['plastic'].net,False),('plastic_disabled',learners['plastic'].net,True)]
            for name,net,disable in arms:
                if expired(): break
                monitor.phase = f'seed {seed} eval {name}'
                result = evaluate(net,disable,worlds,cfg.life,8,monitor,name,device)
                monitor.eval_time += result['seconds']
                rr['evaluation'][name] = result
                print(f'seed {seed} {name:17s} score={result["score"]:.4f} achievements={result["mean_achievements"]:.3f} reward={result["mean_reward"]:.3f} seconds={result["seconds"]:.2f}',flush=True)
                save()
            del arms, learners, net
            if len(rr['evaluation']) != 4:
                break
        complete = [s for s,r in report['seeds'].items() if r['rounds']==args.rounds and len(r['evaluation'])==4]
        print('INDEPENDENT TRAINING SEED SUMMARY:', complete, flush=True)
        for name in ('random','recurrent','plastic_disabled'):
            if not complete: continue
            diffs = [report['seeds'][s]['evaluation']['plastic']['score']-report['seeds'][s]['evaluation'][name]['score'] for s in complete]
            result = dict(per_seed_deltas=diffs,mean_delta=float(np.mean(diffs)),wins=int(sum(d>0 for d in diffs)),n=len(diffs))
            report['comparisons']['plastic_vs_'+name] = result
            print('plastic_vs_'+name, json.dumps(result), flush=True)
        report['status'] = 'complete' if len(complete)==len(args.seeds) else 'partial_budget'
        # Screening only, not a significance test. All three comparisons must agree in all new seeds.
        report['screen'] = ('consistent_positive_signal' if len(complete)==len(args.seeds) and all(c['wins']==len(complete) for c in report['comparisons'].values()) else 'not_consistently_positive_or_incomplete')
        print(report['status'],report['screen'],flush=True)
    except BaseException as exc:
        report['status'] = 'interrupted_or_failed'
        report['error'] = repr(exc)
        raise
    finally:
        monitor.close()
        save()
        print('Report:',out/'report.json',flush=True)


if __name__ == '__main__':
    main()
