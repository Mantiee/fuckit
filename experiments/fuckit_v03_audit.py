"""Paired CUDA re-evaluation of v0.3. Requires fuckit_v03_fixed.py beside this file.
No change to the original evolutionary algorithm. No CPU fallback.
"""
import argparse
import datetime as dt
import itertools
import json
import time
from pathlib import Path

import torch
import fuckit_v03_fixed as v


def means(m):
    return {k: [float(y) for y in x.mean((1, 2)).tolist()] for k, x in m.items()}


def matched(dna, seed):
    """All four evolved populations face each of the same four settings."""
    result = {}
    for comp, board in itertools.product((False, True), repeat=2):
        totals = []
        for r in range(4):
            g = v.generator(seed + 100*r)
            p = [v.perm(g) for _ in range(3)]
            m, _, _ = v.life(dna, *p, v.empty_board(), v.generator(seed+100*r+1),
                            competition=(comp,)*v.A, social=(board,)*v.A,
                            switches=(16,32), explore=False)
            totals.append(means(m))
        result[f'competition_{int(comp)}_board_{int(board)}'] = {
            k: [sum(z[k][i] for z in totals)/len(totals) for i in range(v.A)]
            for k in totals[0]}
    return result


def duel(dna, seed):
    """Pairwise mixed arenas; both lineages share the same food pools.
    Half of each lineage is selected on each of two alternating halves. Swap
    placement to counterbalance the common noise and position in the tensor.
    A separate empty-board condition permits fresh communication.
    """
    out = []
    n = v.N//2
    for a,b in itertools.combinations(range(v.A),2):
        for comm in (False,True):
            samples=[]
            for r in range(4):
                g=v.generator(seed+100*r)
                p=[v.perm(g) for _ in range(3)]
                sl=slice((r%2)*n,(r%2+1)*n)
                for reverse in (False,True):
                    left,right=(b,a) if reverse else (a,b)
                    mixed={}
                    for key,x in dna.items():
                        pair=torch.cat((x[left,:,sl],x[right,:,sl]),dim=1)
                        mixed[key]=pair.unsqueeze(0).expand(v.A,*pair.shape).clone()
                    m,_,_=v.life(mixed,*p,v.empty_board(),v.generator(seed+100*r+1),
                                 competition=(True,)*v.A,social=(comm,)*v.A,
                                 switches=(16,32),explore=False)
                    x=m['energy'][0]; s=m['survival'][0]
                    e1,e2=float(x[:,:n].mean().item()),float(x[:,n:].mean().item())
                    s1,s2=float(s[:,:n].mean().item()),float(s[:,n:].mean().item())
                    samples.append((e2,e1,s2,s1) if reverse else (e1,e2,s1,s2))
            avg=[sum(s[i] for s in samples)/len(samples) for i in range(4)]
            out.append({'a':v.ARMS[a],'b':v.ARMS[b],'fresh_board':comm,
                        'a_energy':avg[0],'b_energy':avg[1],
                        'a_survival':avg[2],'b_survival':avg[3],
                        'a_minus_b':avg[0]-avg[1], 'placements':len(samples)})
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--generations',type=int,default=80)
    ap.add_argument('--seeds',type=int,default=3)
    ap.add_argument('--max-seconds',type=float,default=1800)
    args=ap.parse_args()
    if min(args.generations,args.seeds,args.max_seconds)<=0: ap.error('positive arguments required')
    if not torch.cuda.is_available(): raise SystemExit('CUDA required.')
    name=torch.cuda.get_device_name(0)
    if '3090' not in name: raise SystemExit(f'Expected RTX 3090 on cuda:0, got {name}.')
    print(f'{name}; torch {torch.__version__}; CUDA {torch.version.cuda}',flush=True)
    print('v0.3 audit: paired evaluation, mixed-population competition; no new learning algorithm.',flush=True)
    start=time.perf_counter(); report={'version':'v0.3-audit','device':name,'config':vars(args),'arms':list(v.ARMS),'seeds':[]}
    for s in range(args.seeds):
        if time.perf_counter()-start>=args.max_seconds: break
        g=v.generator(10000+s); dna=v.init(g)
        # Original main consumed separate seeded evaluation RNGs only, so skipping
        # that evaluation does not change the original training generator sequence.
        board=v.empty_board(); p=v.perm(g); completed=0
        for gen in range(args.generations):
            if time.perf_counter()-start>=args.max_seconds: break
            next_p=v.perm(g)
            m,board,p=v.life(dna,p,next_p,next_p,board,g)
            completed+=1
            if gen==0 or (gen+1)%20==0 or gen+1==args.generations:
                x=means(m)['energy']
                print(f'Seed {s} gen {gen+1}/{args.generations}: '+ ' | '.join(f'{a} {e:.2f}' for a,e in zip(v.ARMS,x)),flush=True)
            if gen+1<args.generations and time.perf_counter()-start<args.max_seconds:
                dna=v.evolve(dna,m['energy'],g)
        if completed!=args.generations: break
        print(f'Seed {s}: evaluating matched environments and duels',flush=True)
        common=matched(dna,810000+s*1000)
        duels=duel(dna,920000+s*1000)
        for k,r in common.items():
            print('  '+k+': '+' | '.join(f'{a}={e:.3f}' for a,e in zip(v.ARMS,r['energy'])),flush=True)
        for r in duels:
            print(f'  duel board={int(r["fresh_board"])} {r["a"]} {r["a_energy"]:.3f} vs {r["b"]} {r["b_energy"]:.3f}',flush=True)
        report['seeds'].append({'seed':s,'generations':completed,'matched':common,'duels':duels})
    torch.cuda.synchronize()
    report['elapsed_seconds']=time.perf_counter()-start
    report['complete']=len(report['seeds'])==args.seeds
    stamp=dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    path=Path(__file__).resolve().with_name(f'fuckit_v03_audit_{stamp}.json')
    path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'Completed {len(report["seeds"])}/{args.seeds} seeds; {report["elapsed_seconds"]:.1f}s',flush=True)
    print(f'Report: {path}',flush=True)
    print('No automatic GO: this audits specialization, not general intelligence or learning from others\' errors.',flush=True)


if __name__=='__main__':
    with torch.inference_mode(): main()
