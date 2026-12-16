"""Fuckit v0.8: executable skills + context-dependent search rules.
Exploratory ARC-AGI-2 TRAINING-split experiment; NOT an AGI claim or official score.
No external model, gradient descent, test-output feedback or evaluation-set access.
"""
import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import math
import os
import random
import subprocess
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

# Small irregular grids and Python search are CPU work, not GPU work.
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(key, '1')
import numpy as np

URL = 'https://codeload.github.com/arcprize/ARC-AGI-2/zip/refs/heads/main'
OPS = ('r90','r180','r270','flipx','flipy','transpose','crop','largest','smallest',
       'outline','fillbox','center','majority','minority','zero_bg','tilex2','tiley2',
       'tile2','repeat2','repeat3','half','top','bottom','left','right','gravityd',
       'gravityu','gravityl','gravityr','mirrorx','mirrory','dedup')
BUDGETS = (32,128,512,2048)


def bg(g):
    return int(np.bincount(g.ravel(), minlength=10).argmax())


def bbox(mask):
    y,x=np.nonzero(mask)
    if not len(y): return None
    return slice(y.min(),y.max()+1),slice(x.min(),x.max()+1)


def components(g):
    h,w=g.shape; b=bg(g); seen=set(); result=[]
    for y,x in zip(*np.nonzero(g!=b)):
        y,x=int(y),int(x)
        if (y,x) in seen: continue
        c=int(g[y,x]); pts=[(y,x)]; seen.add((y,x))
        for yy,xx in pts:
            for i,j in ((yy-1,xx),(yy+1,xx),(yy,xx-1),(yy,xx+1)):
                if 0<=i<h and 0<=j<w and (i,j) not in seen and g[i,j]==c:
                    seen.add((i,j)); pts.append((i,j))
        result.append((c,pts))
    return result


def op(g,name):
    h,w=g.shape
    if name=='r90': out=np.rot90(g)
    elif name=='r180': out=np.rot90(g,2)
    elif name=='r270': out=np.rot90(g,3)
    elif name=='flipx': out=g[:,::-1]
    elif name=='flipy': out=g[::-1]
    elif name=='transpose': out=g.T
    elif name in ('crop','center','outline','fillbox','zero_bg','majority','minority','largest','smallest','gravityd','gravityu','gravityl','gravityr'):
        b=bg(g); m=g!=b; box=bbox(m)
        if name=='zero_bg': out=np.where(m,g,0)
        elif box is None: return None
        elif name=='crop': out=g[box]
        elif name in ('largest','smallest'):
            cs=components(g)
            if not cs: return None
            c,pts=(max if name=='largest' else min)(cs,key=lambda p:len(p[1])); mask=np.zeros_like(m)
            yy,xx=zip(*pts); mask[yy,xx]=True; out=np.where(mask,g,b)[bbox(mask)]
        elif name in ('majority','minority'):
            colors,counts=np.unique(g[m],return_counts=True); c=colors[(np.argmax if name=='majority' else np.argmin)(counts)]
            out=np.where(g==c,g,b)
        elif name=='center':
            crop=g[box]; ch,cw=crop.shape; out=np.full_like(g,b); y=(h-ch)//2; x=(w-cw)//2; out[y:y+ch,x:x+cw]=crop
        elif name in ('outline','fillbox'):
            colors,counts=np.unique(g[m],return_counts=True); c=colors[np.argmax(counts)]
            out=np.full_like(g,b); out[box]=c
            if name=='outline':
                y,x=box
                if y.stop-y.start>2 and x.stop-x.start>2: out[y.start+1:y.stop-1,x.start+1:x.stop-1]=b
        else:
            t=g.T if name in ('gravityl','gravityr') else g
            out=np.full_like(t,b)
            for j in range(t.shape[1]):
                col=t[:,j]; nz=col[col!=b]
                if len(nz):
                    if name in ('gravityd','gravityr'): out[-len(nz):,j]=nz
                    else: out[:len(nz),j]=nz
            if name in ('gravityl','gravityr'): out=out.T
    elif name=='tilex2': out=np.tile(g,(1,2))
    elif name=='tiley2': out=np.tile(g,(2,1))
    elif name=='tile2': out=np.tile(g,(2,2))
    elif name=='repeat2': out=g.repeat(2,0).repeat(2,1)
    elif name=='repeat3': out=g.repeat(3,0).repeat(3,1)
    elif name=='half':
        if h%2 or w%2: return None
        out=g[::2,::2]
    elif name=='top': out=g[:h//2]
    elif name=='bottom': out=g[(h+1)//2:]
    elif name=='left': out=g[:,:w//2]
    elif name=='right': out=g[:,(w+1)//2:]
    elif name=='mirrorx': out=np.concatenate((g,g[:,::-1]),1)
    elif name=='mirrory': out=np.concatenate((g,g[::-1]),0)
    elif name=='dedup':
        out=g[np.r_[True,np.any(g[1:]!=g[:-1],axis=1)]]
        out=out[:,np.r_[True,np.any(out[:,1:]!=out[:,:-1],axis=0)]]
    else: raise ValueError(name)
    if out.ndim!=2 or not out.size or max(out.shape)>30: return None
    return np.ascontiguousarray(out,dtype=np.uint8)


def transform(grids, program):
    result=grids
    for name in program:
        result=tuple(op(g,name) for g in result)
        if any(g is None for g in result): return None
    return result


def fingerprint(grids):
    return tuple((g.shape,g.tobytes()) for g in grids)


def mismatch(grids,targets):
    v=0.
    for g,t in zip(grids,targets):
        if g.shape==t.shape: v+=float(np.mean(g!=t))
        else: v+=1+abs(g.shape[0]-t.shape[0])/30+abs(g.shape[1]-t.shape[1])/30
    return v/len(targets)


def signature(grids,targets):
    # Fixed, task-independent observables of a subproblem, not a task ID.
    rel=[]
    for g,t in zip(grids,targets):
        h,w=g.shape; y,x=t.shape
        a=set(np.unique(g).tolist()); b=set(np.unique(t).tolist())
        rel.append((h==y and w==x,h==x and w==y,y<=h and x<=w,y>=h and x>=w,
                    a==b,b<=a,len(b)<len(a),len(b)>len(a),bg(g)==bg(t)))
    return tuple(int(all(z[i] for z in rel)) for i in range(len(rel[0])))


def fit_recolor(grids,targets):
    if any(g.shape!=t.shape for g,t in zip(grids,targets)): return None
    lut=np.arange(10,dtype=np.uint8); seen={}
    for g,t in zip(grids,targets):
        for c in np.unique(g):
            ys=np.unique(t[g==c]); c=int(c)
            if len(ys)!=1 or (c in seen and seen[c]!=int(ys[0])): return None
            seen[c]=int(ys[0]); lut[c]=ys[0]
    return lut


def verify(grids,targets,tests):
    # Directly solve the remaining color mapping; same strong shortcut in every arm.
    if all(np.array_equal(g,t) for g,t in zip(grids,targets)): return tests, None
    lut=fit_recolor(grids,targets)
    if lut is None: return None
    return tuple(lut[g] for g in tests),lut.tolist()


def search(task, mode, knowledge, budget, beam, collect=False):
    t0=time.perf_counter(); train=task['train']; test=task['test']
    x=tuple(np.array(p['input'],dtype=np.uint8) for p in train)
    y=tuple(np.array(p['output'],dtype=np.uint8) for p in train)
    tx=tuple(np.array(p['input'],dtype=np.uint8) for p in test)
    # Test output is never read by search or knowledge acquisition.
    logs=collections.defaultdict(lambda:[0,0.,0]); calls=0; attempts=0
    checkpoints={}; timings={}
    init=verify(x,y,tx)
    def finish(result,prog):
        elapsed=time.perf_counter()-t0
        for b in BUDGETS:
            if b not in checkpoints:
                checkpoints[b]=None if result is None else [g.tolist() for g in result[0]]
                timings[b]=elapsed
        return dict(predictions=checkpoints, seconds=timings, elapsed=elapsed,attempts=attempts,
                    primitive_grid_calls=calls,program=list(prog), recolor=None if result is None else result[1],
                    logs=[(list(k[0]),k[1],v) for k,v in logs.items()] if collect else [])
    if init is not None: return finish(init,())
    # Same primitive and learned macro library for both learned arms.
    macros=knowledge.get('macros',[]) if mode!='static' else []
    library=[(n,) for n in OPS]+[tuple(p) for p in macros]
    global_score=knowledge.get('global',{}); cond=knowledge.get('conditional',{})
    frontier=[(mismatch(x,y),(),x,tx)]; seen={fingerprint(x+tx)}
    for depth in range(3):
        nxt=[]
        for old,prog,g,gg in frontier:
            sig=signature(g,y)
            def rank(p):
                key='|'.join(p); prior=global_score.get(key,0.)
                if mode=='brain':
                    # Executable contextual guard with Bayesian shrinkage to global evidence.
                    local=cond.get(str(sig),{}).get(key)
                    if local is not None:
                        n,s=local; prior=(s+8*prior)/(n+8)
                return -prior
            ordered=library if mode=='static' else sorted(library,key=rank)
            for p in ordered:
                if len(prog)+len(p)>6: continue
                if attempts>=budget: return finish(None,())
                attempts+=1; calls+=len(p)*(len(g)+len(gg))
                result=transform(g+gg,p)
                if result is None: gain=-0.25; exact=False
                else:
                    a,b=result[:len(g)],result[len(g):]; err=mismatch(a,y)
                    vr=verify(a,y,b); exact=vr is not None; gain=(old-err)+int(exact)*2
                    if exact:
                        if collect:
                            z=logs[(sig,'|'.join(p))]; z[0]+=1; z[1]+=gain; z[2]+=1
                        return finish(vr,prog+p)
                    fp=fingerprint(result)
                    if fp not in seen:
                        seen.add(fp); nxt.append((err,prog+p,a,b))
                if collect:
                    z=logs[(sig,'|'.join(p))]; z[0]+=1; z[1]+=gain; z[2]+=int(exact)
                # Record elapsed and no solution at crossed budgets. Later success cannot leak backwards.
                if attempts in BUDGETS:
                    checkpoints[attempts]=None; timings[attempts]=time.perf_counter()-t0
        if not nxt: break
        nxt.sort(key=lambda q:(q[0],len(q[1])))
        frontier=nxt[:beam]
    return finish(None,())


def learn(results):
    glob=collections.defaultdict(lambda:[0,0.]); loc=collections.defaultdict(lambda:collections.defaultdict(lambda:[0,0.])); macros=collections.Counter()
    for r in results:
        if len(r['program'])>1 and len(r['program'])<=3: macros[tuple(r['program'])]+=1
        for sig,key,(n,s,_) in r['logs']:
            for z in (glob[key],loc[str(tuple(sig))][key]): z[0]+=n; z[1]+=s
    learned=[list(p) for p,_ in macros.most_common(24)]
    priors={k:s/max(n,1) for k,(n,s) in glob.items()}
    # Macros are actual successful executable compositions, not stored answer grids.
    for p,n in macros.most_common(24): priors['|'.join(p)]=2*n/(n+5)
    return dict(macros=learned,global_scores=priors,**{'global':priors,'conditional':{k:dict(v) for k,v in loc.items()}})


def source_worker(item):
    name,task,beam=item
    # Source learning uses only demonstrations. Its test output is never accessed.
    return name,search(task,'static',{},BUDGETS[-1],beam,True)


def test_worker(item):
    name,task,mode,knowledge,beam=item
    r=search(task,mode,knowledge,BUDGETS[-1],beam)
    truth=[p['output'] for p in task['test']]
    r['correct']={b:(v is not None and v==truth) for b,v in r.pop('predictions').items()}
    r.pop('logs'); return name,r


def bounded_map(pool, fn, items, workers, deadline):
    # At most 2*workers pending jobs. Stop admitting work at the soft deadline.
    todo=iter(items); pending=set()
    def add():
        if time.perf_counter()>=deadline: return False
        try: item=next(todo)
        except StopIteration: return False
        pending.add(pool.submit(fn,item)); return True
    for _ in range(2*workers):
        if not add(): break
    while pending:
        done,pending=cf.wait(pending,return_when=cf.FIRST_COMPLETED)
        for f in done:
            yield f.result()
            add()


def smoke():
    a=[[1,0,2],[0,3,4]]; b=[[5,6],[7,8],[9,0]]
    def make(g): return np.rot90(np.array(g)).tolist()
    task={'train':[{'input':a,'output':make(a)},{'input':b,'output':make(b)}], 'test':[{'input':[[1,2,3],[4,5,6]],'output':[[3,6],[2,5],[1,4]]}]}
    for mode in ('static','global','brain'):
        r=search(task,mode,{},2048,12,True)
        assert r['predictions'][2048]==[task['test'][0]['output']]
        altered=json.loads(json.dumps(task)); altered['test'][0]['output']=[[9]]
        assert search(altered,mode,{},2048,12)['predictions']==r['predictions']
    r=search(task,'static',{},2048,12,True); k=learn([r]); assert k['global'] and k['conditional']
    # Every operation must leave its input intact and return a bounded grid or None.
    g=np.array(a,dtype=np.uint8); original=g.copy()
    for n in OPS:
        out=op(g,n); assert np.array_equal(g,original); assert out is None or (out.ndim==2 and max(out.shape)<=30)
    # Budget boundaries must not report a future solution; test labels are not inputs.
    harder={'train':[{'input':[[0,0,0],[0,2,3],[0,4,0]],'output':[[3,0],[2,4]]}], 'test':[{'input':[[0,0,0],[0,5,6],[0,7,0]]}]}
    r=search(harder,'static',{},2048,16,True)
    assert r['attempts']>0 and all(r['predictions'][b] is None or b>=r['attempts'] for b in BUDGETS)
    # A fixture for compiled memory; no test answer is read even when absent.
    learned=learn([r]); assert learned['global'] and learned['conditional']
    print('SMOKE PASS',flush=True)


def load_data(path):
    if not path.exists():
        print('Downloading official ARC-AGI-2 archive (training files only will be read)',flush=True)
        tmp=path.with_suffix('.tmp')
        with urllib.request.urlopen(URL,timeout=30) as src,open(tmp,'wb') as out:
            while True:
                chunk=src.read(1024*1024)
                if not chunk: break
                out.write(chunk)
        os.replace(tmp,path)
    raw=path.read_bytes(); archive_hash=hashlib.sha256(raw).hexdigest(); data=[]
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if '/data/training/' in name and name.endswith('.json'):
                task=json.loads(z.read(name)); data.append((Path(name).stem,task))
    if len(data)<500: raise RuntimeError(f'Expected official training split, found {len(data)} tasks')
    data.sort(key=lambda t:hashlib.sha256(('fuckit-v08-fixed-split:'+t[0]).encode()).hexdigest())
    return data,archive_hash


def main():
    p=argparse.ArgumentParser(); p.add_argument('--smoke',action='store_true'); p.add_argument('--data',type=Path,default=Path('ARC-AGI-2.zip')); p.add_argument('--workers',type=int,default=min(12,os.cpu_count() or 1)); p.add_argument('--max-seconds',type=float,default=600); args=p.parse_args()
    smoke()
    if args.smoke:return
    if args.workers<1 or args.max_seconds<=0: p.error('Positive workers and budget required')
    start=time.perf_counter(); state={'phase':'download','done':0,'total':1,'stage_start':start}; stop=threading.Event()
    def monitor():
        try: import psutil
        except ImportError: psutil=None
        while not stop.is_set():
            t=time.perf_counter()-start; done=state['done']; total=state['total']; stage_elapsed=max(.001,time.perf_counter()-state['stage_start']); eta=stage_elapsed*(total-done)/done if done else None
            cpu=f'CPU {psutil.cpu_percent()}% RAM {psutil.virtual_memory().percent}%' if psutil else 'CPU/RAM unavailable'
            try: gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw','--format=csv,noheader,nounits'],text=True,timeout=2).strip()
            except Exception: gpu='unavailable'
            print(f"[{state['phase']}] {done}/{total} elapsed {t:.1f}s ETA {eta if eta is not None else 'unknown'} | {done/stage_elapsed:.2f} tasks/s | {cpu} | GPU %/MiB/totalMiB/C/W {gpu}",flush=True); stop.wait(5)
    thread=threading.Thread(target=monitor,daemon=True); thread.start()
    out=Path('fuckit_v08_runs')/time.strftime('%Y%m%d_%H%M%S'); out.mkdir(parents=True,exist_ok=False)
    report={'status':'running','decision':'INCOMPLETE','source':{},'tasks':{},'config':{'workers':args.workers,'budgets':BUDGETS,'beam':16,'source_count':160,'heldout_count':160}}
    def save():
        path=out/'report.json'; tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8'); os.replace(tmp,path)
    try:
        data,h=load_data(args.data); report['dataset_sha256']=h
        report['common_data_seconds']=time.perf_counter()-start
        source=data[:160]; heldout=data[160:320]; report['source_ids']=[n for n,_ in source]; report['heldout_ids']=[n for n,_ in heldout]
        state.update(phase='source discovery',done=0,total=160,stage_start=time.perf_counter()); t=time.perf_counter(); results={}
        deadline=start+args.max_seconds
        with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
            for name,r in bounded_map(pool,source_worker,[(n,x,16) for n,x in source],args.workers,deadline):
                results[name]=r; state['done']+=1
            if len(results)!=len(source):
                report['status']='partial_budget'; report['source_completed']=len(results); return
            results=[results[n] for n,_ in source]
            tc=time.perf_counter(); knowledge=learn(results); compile_seconds=time.perf_counter()-tc
            (out/'brain.json').write_text(json.dumps(knowledge,indent=2),encoding='utf-8')
            source_seconds=time.perf_counter()-t
            report['source']={'seconds':source_seconds,'compile_seconds':compile_seconds,'solved_demonstrations':sum(r['predictions'][2048] is not None for r in results),'attempts':sum(r['attempts'] for r in results),'primitive_grid_calls':sum(r['primitive_grid_calls'] for r in results),'macros':knowledge['macros'],'context_rules':len(knowledge['conditional'])}
            save(); report['arm_wall_seconds']={}
            for mode in ('static','global','brain'):
                state.update(phase='heldout '+mode,done=0,total=160,stage_start=time.perf_counter()); t=time.perf_counter()
                for name,r in bounded_map(pool,test_worker,[(n,x,mode,knowledge if mode!='static' else {},16) for n,x in heldout],args.workers,deadline):
                    report['tasks'].setdefault(name,{})[mode]=r; state['done']+=1
                report['arm_wall_seconds'][mode]=time.perf_counter()-t; save()
                if state['done']!=len(heldout): report['status']='partial_budget';return
        curves={}
        for mode in ('static','global','brain'):
            curves[mode]={}
            for b in BUDGETS:
                rs=[r[mode] for r in report['tasks'].values()]
                elapsed=sum(r['seconds'][b] for r in rs)
                # Curves use summed worker wall seconds, not parallel wall-clock.
                acquisition=(sum(r['elapsed'] for r in results)+compile_seconds) if mode!='static' else 0.
                curves[mode][b]={'solved':sum(r['correct'][b] for r in rs),'worker_seconds':elapsed,'all_in_worker_seconds':elapsed+acquisition}
        report['curves']=curves; print(json.dumps(curves,indent=2),flush=True)
        all_in={m:report['arm_wall_seconds'][m]+report['common_data_seconds']+(source_seconds if m!='static' else 0.) for m in curves}
        report['all_in_wall_seconds']=all_in
        q=curves['brain'][2048]['solved']; ratios={m:all_in[m]/max(all_in['brain'],1e-9) for m in ('static','global')}
        # Do not call a higher-quality but incomparable result a measured speedup.
        # This gate is for replication only, against INTERNAL controls, not SOTA.
        gate=q>=32 and all(q==curves[m][2048]['solved'] and ratios[m]>=10 for m in ratios)
        report['gate']={'brain_solved':q,'equal_quality_wall_ratios':ratios,'passes':gate}
        report['decision']='REPLICATE_EXTERNAL_BASELINES' if gate else 'NO_BREAKTHROUGH'; report['status']='complete'
        print(json.dumps(report['gate'],indent=2),report['decision'],flush=True)
    except BaseException as e:
        report['status']='error';report['error']=repr(e);raise
    finally:
        stop.set();thread.join(timeout=3);report['wall_seconds']=time.perf_counter()-start;save();print('Report:',out/'report.json',flush=True)

if __name__=='__main__':main()
