"""Reference inference, float64; no pickle or generated code execution."""
import argparse, json, math, os, platform, statistics, time, hashlib
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import opt_einsum as oe

ALPH='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_'
ARMS=('numpy_ve','oe_greedy','oe_random_greedy')

def load_compact(path):
    nets=[]
    for line in Path(path).read_text().splitlines():
        n=json.loads(line); vs=n['vs']; cards=n['card']; fs=[]
        for ids,code in n['factors']:
            vals=[]
            for i in range(0,len(code),n['w']):
                j=0
                for c in code[i:i+n['w']]: j=j*64+ALPH.index(c)
                vals.append(n['dict'][j])
            fs.append({'v':[vs[i] for i in ids],'child':vs[ids[-1]],'a':vals})
        state=1501; qs=[]
        def rand():
            nonlocal state
            state=(1664525*state+1013904223)&0xffffffff
            return state/4294967296
        for i,ref in enumerate(n['references']):
            pool=list(vs); t={}; e={}
            for dest,count in [(t,1+i%2),(e,1+(i//2)%2)]:
                for _ in range(count):
                    v=pool.pop(int(rand()*len(pool))); dest[v]=int(rand()*cards[vs.index(v)])
            qs.append({'id':i,'target':t,'evidence':e,'reference':ref})
        nets.append(({'name':n['name'],'states':{v:list(range(c)) for v,c in zip(vs,cards)},'factors':fs},qs))
    return nets

def prepare(net):
    card={v:len(s) for v,s in net['states'].items()}; fs=[]
    for f in net['factors']:
        v=tuple(f['v']); a=np.array(f['a'],dtype=np.float64).reshape([card[x] for x in v]); z=a.sum(axis=-1,keepdims=True)
        if v[-1]!=f['child'] or not np.isfinite(a).all() or a.min()<0 or a.max()>1 or np.any(z<=0) or np.max(abs(z-1))>2e-5: raise ValueError(f'bad CPT {v}')
        fs.append((v,a/z))
    if len(fs)!=len(card) or set(v[-1] for v,_ in fs)!=set(card): raise ValueError('incomplete network')
    return card,fs

def inputs(card,fs,q):
    keep=tuple(q['target']); e=q['evidence']; needed=set(keep)|set(e)
    while True:
        old=len(needed)
        for v,_ in fs:
            if v[-1] in needed: needed.update(v)
        if len(needed)==old: break
    return keep,[(tuple(x for x in v if x not in e),a[tuple(e.get(x,slice(None)) for x in v)]) for v,a in fs if v[-1] in needed]

def plan_ve(card,fs,keep):
    scopes=[v for v,_ in fs]; hidden=set().union(*map(set,scopes))-set(keep); plan=[]
    while hidden:
        def cost(x): return math.prod(card[y] for y in set().union(*(set(v) for v in scopes if x in v)))
        x=min(hidden,key=lambda x:(cost(x),x)); group=[v for v in scopes if x in v]; u=tuple(sorted(set().union(*map(set,group)))); out=tuple(y for y in u if y!=x)
        plan.append((x,u,out)); scopes=[v for v in scopes if x not in v]+[out]; hidden.remove(x)
    return plan

def execute_ve(card,fs,keep,plan):
    peak=max((a.size for _,a in fs),default=1); flops=0
    for x,u,out in plan:
        g=[(v,a) for v,a in fs if x in v]; fs=[(v,a) for v,a in fs if x not in v]; n=math.prod(card[y] for y in u); peak=max(peak,n); flops+=n*(len(g)-1)+n-math.prod(card[y] for y in out)
        a=None
        for v,b in g:
            order=sorted(range(len(v)),key=lambda i:u.index(v[i])); b=b.transpose(order).reshape([card[y] if y in v else 1 for y in u]); a=b if a is None else a*b
        fs.append((out,a.sum(axis=u.index(x))))
    args=[]; ids={v:i for i,v in enumerate(card)}
    for v,a in fs: args.extend([a,[ids[x] for x in v]])
    a=oe.contract(*args,[ids[x] for x in keep],optimize=False)
    flops+=math.prod(card[x] for x in keep)*max(0,len(fs)-1)
    return a,flops,max(peak,a.size)

def solve(card,fs,q,arm):
    start=time.perf_counter_ns(); keep,f=inputs(card,fs,q); ready=time.perf_counter_ns()
    if arm=='numpy_ve':
        plan=plan_ve(card,f,keep); planned=time.perf_counter_ns(); a,flops,peak=execute_ve(card,f,keep,plan)
    else:
        ids={v:i for i,v in enumerate(card)}; args=[]
        for v,a in f: args.extend([a,[ids[x] for x in v]])
        args.append([ids[x] for x in keep]); path,info=oe.contract_path(*args,optimize='greedy' if arm=='oe_greedy' else 'random-greedy'); planned=time.perf_counter_ns()
        a=oe.contract(*args,optimize=path); flops=int(info.opt_cost); peak=int(info.largest_intermediate)
    den=float(a.sum()); value=float(a[tuple(q['target'][x] for x in keep)]/den) if den>0 else None
    end=time.perf_counter_ns(); return dict(value=value,prep_ns=ready-start,plan_ns=planned-ready,compute_ns=end-planned,total_ns=end-start,flops=flops,peak=peak)

def run(nets,rounded=False):
    start=time.perf_counter(); rows=[]; failures=[]; model_prep={}; total=sum(len(qs) for _,qs in nets); done=0
    for net,qs in nets:
        t=time.perf_counter_ns(); card,fs=prepare(net); prepare_ns=time.perf_counter_ns()-t; model_prep[net['name']]=prepare_ns
        for q in qs:
            results={}; reference=q['reference']; comparison=None if rounded else reference
            for arm in ARMS:
                trials=[solve(card,fs,q,arm) for _ in range(1 if arm=='oe_random_greedy' else 5)]
                result={k:int(statistics.median(r[k] for r in trials)) for k in ('prep_ns','plan_ns','compute_ns','total_ns')}; result.update({k:trials[0][k] for k in ('value','flops','peak')}); results[arm]=result
                if rounded and arm=='numpy_ve': comparison=result['value']
                if any(r['value'] is None or comparison is None or abs(r['value']-comparison)>1e-10 for r in trials): failures.append([net['name'],q['id'],arm])
            rows.append({'net':net['name'],'id':q['id'],'reference':q['reference'],'results':results}); done+=1
            if done%12==0 or done==total:
                elapsed=time.perf_counter()-start; print(f'{done}/{total} elapsed={elapsed:.2f}s ETA={elapsed*(total-done)/done:.2f}s throughput={done/elapsed:.1f} queries/s',flush=True)
        print(net['name'],'model_prepare_ms',prepare_ns/1e6,flush=True)
    summary={}
    for arm in ARMS:
        a=[r['results'][arm] for r in rows]; summary[arm]={k:sum(r[k] for r in a) for k in ('prep_ns','plan_ns','compute_ns','total_ns','flops')}; summary[arm].update(peak=max(r['peak'] for r in a),p50_ns=int(np.median([r['total_ns'] for r in a])),p95_ns=int(np.percentile([r['total_ns'] for r in a],95)),max_error=max((abs(r['results'][arm]['value']-r['reference']) for r in rows if r['results'][arm]['value'] is not None),default=None))
    return dict(rows=rows,failures=failures,summary=summary,model_prepare_ns=model_prep,rounded=rounded,wall_s=time.perf_counter()-start,versions={'python':platform.python_version(),'numpy':np.__version__,'opt_einsum':oe.__version__},blas_threads=1)

def main():
    p=argparse.ArgumentParser(); p.add_argument('input'); p.add_argument('--json',action='store_true'); p.add_argument('--rounded',action='store_true'); p.add_argument('--out',default='fuckit_v015b_native_report.json'); a=p.parse_args()
    if a.json:
        d=json.loads(Path(a.input).read_text()); nets=[(n,d['queries'][n['name']]) for n in d['networks']]
    else: nets=load_compact(a.input)
    report=run(nets,a.rounded); report['input_sha256']=hashlib.sha256(Path(a.input).read_bytes()).hexdigest(); Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False)); print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2)); return bool(report['failures'])
if __name__=='__main__': raise SystemExit(main())
