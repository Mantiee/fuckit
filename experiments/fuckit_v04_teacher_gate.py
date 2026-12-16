"""Controlled culture bootstrap diagnostic. No actual LLM or AGI claim.
Requires fuckit_v04_experiment.py and fuckit_v04_core.py in the same folder.
All simulation and candidate scoring on CUDA RTX 3090. Teacher is deterministic:
public, verified demonstration maps from separate training tasks, never a test answer.
"""
import argparse
import json
import random
import time
from pathlib import Path
import torch
import fuckit_v04_experiment as e

ARMS = ('private', 'demo_success', 'demo_success_failure', 'demo_fixed', 'beam_private', 'beam_demo', 'enumerate_demo')


def new_archive(dev, maps, meta, mode):
    a = e.Archive(dev)
    if mode == 'none':
        return a
    # Same 16 record slots. In success-only, each of eight demonstrations is
    # offered twice; in mixed, each is offered once with one failed variant.
    a.maps = torch.cat((maps[:8], maps[:8] if mode == 'success' else maps[8:]), 0).clone()
    a.meta = torch.cat((meta[:8], meta[:8] if mode == 'success' else meta[8:]), 0).clone()
    return a


def make_curriculum(seed, dev, prim):
    r = random.Random(seed)
    g = torch.Generator(device=dev).manual_seed(seed)
    x = prim[0]
    maps, failures, rows, failrows = [], [], [], []
    # Demonstration tools: independently generated, verified training maps.
    for i in range(8):
        y = x.clone()
        for _ in range(3):
            y = prim[r.randrange(1, e.P)][y]
        # A real failed alternative to the SAME demonstration goal.
        z = prim[1][y]
        ex = torch.randperm(e.D, device=dev, generator=g)[:e.K]
        s, exact = e.score(torch.stack((y, z)), y, ex)
        assert int(exact[0].item()) == e.K and int(exact[1].item()) == 0
        maps.append(y); failures.append(z)
        rows.append([int(s[0].item()), i % 3, i, i, 1])
        failrows.append([int(s[1].item()), i % 3, i, i, 0])
    # Separate generator streams for development and evaluation.
    def tasks(phase):
        rr = random.Random(seed + 100003 * (phase + 1))
        gg = torch.Generator(device=dev).manual_seed(seed + 100003 * (phase + 1))
        out = []
        for i in range(12):
            kind = ('one_step', 'two_step', 'unlinked')[i % 3]
            # Regenerate rather than append operations: a one-step task must
            # remain exactly one construction step from a demonstration.
            for attempts in range(128):
                j = rr.randrange(8)
                y = x.clone() if kind == 'unlinked' else maps[j].clone()
                n = 5 if kind == 'unlinked' else 1 if kind == 'one_step' else 2
                for _ in range(n):
                    y = prim[rr.randrange(1, e.P)][y]
                known = maps + [t[0] for _, t in out]
                if not bool((torch.stack(known) == y).all(1).any().item()):
                    break
            else:
                raise RuntimeError('Could not generate distinct task')
            perm = torch.randperm(e.D, device=dev, generator=gg)
            out.append((kind, (y, perm[:e.K], perm[e.K:], j % 3, kind != 'unlinked')))
        return out
    # Development and test need disjoint target functions, not just different RNG.
    train, test = tasks(0), tasks(1)
    # Filter overlaps; at least one of each family must survive, else fail closed.
    seen = torch.stack([t[0] for _, t in train])
    test = [(k,t) for k,t in test if not bool((seen==t[0]).all(1).any().item())]
    if any(not any(k == f for k,_ in test) for f in ('one_step','two_step','unlinked')):
        raise RuntimeError('Insufficient disjoint evaluation tasks')
    return torch.stack(maps + failures), torch.tensor(rows + failrows, device=dev, dtype=torch.long), train, test


def enumerate_one(task, prim, maps, cap):
    target, examples, heldout, _, linked = task
    # Same publicly available success maps, exhaustive one-step compositional control.
    # Evaluation examples choose candidate; hidden domain only evaluates it.
    lib = maps[:8]
    a = lib[:, None, :].expand(-1, e.P, -1).reshape(-1,e.D)
    b = prim[None, :, :].expand(8,-1,-1).reshape(-1,e.D)
    pool = torch.unique(torch.cat((prim, lib, b.gather(1,a), a.gather(1,b)),0),dim=0)
    if len(pool)>cap: raise RuntimeError('Enumeration exceeded candidate budget')
    s, ex=e.score(pool,target,examples)
    idx=s.argmax(); q, solved=e.evaluate(pool[idx],target,heldout)
    return dict(accuracy=q, solved=solved, fit=int(ex[idx].item()), linked=linked, candidates=len(pool),
                exact_solution_in_pool=bool((pool==target).all(1).any().item()))


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seeds',type=int,default=3); ap.add_argument('--minutes',type=float,default=5)
    args=ap.parse_args()
    if not 1<=args.seeds<=10 or not 0<args.minutes<=15: ap.error('Invalid budget')
    if not torch.cuda.is_available(): raise SystemExit('CUDA required; no CPU fallback')
    dev=torch.device('cuda:0'); name=torch.cuda.get_device_name(dev)
    if 'RTX 3090' not in name: raise SystemExit('Expected RTX 3090, got '+name)
    print(name, torch.__version__, torch.version.cuda, flush=True)
    print('TEACHER BOOTSTRAP DIAGNOSTIC; deterministic verified demonstrations, NOT LLM. No test-time teacher; frozen public library. No claim of novel intelligence.',flush=True)
    root=Path(__file__).resolve().parent/'fuckit_v04_runs'/time.strftime('%Y%m%d_%H%M%S_teacher_gate')
    root.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter(); prim=e.primitives(dev); report={'device':name,'config':vars(args),'status':'RUNNING','rows':[],'limitations':['Privileged training-only teacher constructs exact demo maps; cost of obtaining knowledge not matched','Demonstration functions are not test targets; linked tasks deliberately compose them','No actual LLM, lifetime structural growth or ecological duels','Mixed archive trades half of successful offers for failed variants; does not infer failure causes','Controller evolves only on development tasks; baseline has same public examples and library, no hidden answers']}
    for seed in range(args.seeds):
        e.sync(); t=time.perf_counter(); maps,meta,train,test=make_curriculum(11000+seed,dev,prim); e.sync(); teacher_seconds=time.perf_counter()-t
        print(f'Seed {seed}: {len(train)} development, {len(test)} disjoint test tasks; teacher setup {teacher_seconds:.4f}s',flush=True)
        for arm in ARMS:
            if time.perf_counter()-start>args.minutes*60:
                report['status']='TIME_LIMIT'; e.write_json(root/'report.json',report); print('TIME_LIMIT',root/'report.json'); return
            mode='none' if arm in ('private','beam_private') else 'mixed' if arm=='demo_success_failure' else 'success'
            ctrl=None if arm.startswith('beam') or arm=='enumerate_demo' else e.Controllers(random.Random(8000+seed),dev)
            for phase,tasks in (('dev',train),('test',test)):
                for j,(kind,task) in enumerate(tasks):
                    if time.perf_counter()-start>args.minutes*60:
                        report['status']='TIME_LIMIT'; e.write_json(root/'report.json',report); print('TIME_LIMIT',root/'report.json'); return
                    # Independent per-task RNG stream shared across arms. Archive
                    # reset to exactly the teacher library; no held-out feedback leaks.
                    g=torch.Generator(device=dev).manual_seed(9000+seed*1000+(phase=='test')*100+j)
                    e.sync(); tick=time.perf_counter()
                    archive=new_archive(dev,maps,meta,mode)
                    if arm=='enumerate_demo': result=enumerate_one(task,prim,maps,e.N*16)
                    elif arm.startswith('beam'): result=e.run_beam(task,prim,archive,g,16,j)
                    else:
                        variant='private' if arm=='private' else 'success_failure' if arm=='demo_success_failure' else 'fixed_social' if arm=='demo_fixed' else 'success'
                        result,_=e.run_evolved(variant,task,prim,ctrl,archive,g,16,j,None,phase=='dev')
                    e.sync(); result.update(seed=seed,arm=arm,phase=phase,family=kind,seconds=time.perf_counter()-tick,teacher_setup_seconds=teacher_seconds)
                    report['rows'].append(result)
                e.write_json(root/'report.json',report)
            rows=[r for r in report['rows'] if r['seed']==seed and r['arm']==arm and r['phase']=='test']
            print(f'  {arm:22s} solved={sum(r["solved"] for r in rows)}/{len(rows)} acc={sum(r["accuracy"] for r in rows)/len(rows):.4f} candidates={sum(r["candidates"] for r in rows)} seconds={sum(r["seconds"] for r in rows):.3f}',flush=True)
    print('\nHELDOUT SUMMARY (by family; no automatic GO)',flush=True)
    for arm in ARMS:
        for family in ('one_step','two_step','unlinked','all'):
            rows=[r for r in report['rows'] if r['arm']==arm and r['phase']=='test' and (family=='all' or r['family']==family)]
            print(f'{arm:22s} {family:10s} solved={sum(r["solved"] for r in rows)}/{len(rows)} acc={sum(r["accuracy"] for r in rows)/max(1,len(rows)):.4f} reads={sum(r.get("archive_reads",0) for r in rows)} failures={sum(r.get("failure_reads",0) for r in rows)} seconds={sum(r["seconds"] for r in rows):.3f}',flush=True)
    report['status']='COMPLETE_DIAGNOSTIC'; report['seconds']=time.perf_counter()-start; e.write_json(root/'report.json',report)
    print(f'{report["status"]}; {report["seconds"]:.2f}s\nReport: {root / "report.json"}',flush=True)

if __name__=='__main__':
    with torch.inference_mode(): main()
