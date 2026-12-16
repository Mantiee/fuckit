"""Pinned original ARGA search runner. Actual solver execution requires network.
No test labels are supplied to the solver subprocess.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import time
import urllib.request

REV = '9787bf0b8d8cf8de377345ac774a93b18a144d30'
FILES = {'ARCGraph.py':'5140dbe6b2fc7c0694db2910f4e3d87027a1ad6a','image.py':'00a1c4ff58c74b956772eaa0ec344b708600308d','task.py':'a2d0e89997224d25a79dd592a4f2765bd197b479','utils.py':'4f757c3d02cbf75f46b9cff70473c863df6855ef','priority_item.py':'5b247f6c42a8fdbb37e0b1c6defd425f09981107','rules.py':'371a30ff2f155f7c4cafd9d93bb5ddde539cd3bd'}
MANIFEST = 'https://raw.githubusercontent.com/Mantiee/fuckit/230b447df9132d39394233ddb78cbc36fe56a9e1/experiments/data/v020a_selection_amended.json'

def blob(data):
    return hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()

def fetch(url, expected=None):
    with urllib.request.urlopen(url,timeout=30) as r:
        data=r.read()
    if expected and blob(data)!=expected:
        raise ValueError('Git blob mismatch: '+url)
    return data

def blinded(task):
    return {'train':task['train'],'test':[{'input':x['input']} for x in task['test']]}

def verify(predictions,task):
    return len(predictions)==len(task['test']) and all(p==x['output'] for p,x in zip(predictions,task['test']))

def worker(source,payload,result,seconds):
    os.environ['MPLBACKEND']='Agg'
    sys.path.insert(0,str(source))
    from task import Task
    from image import Image
    data=json.loads(payload.read_text(encoding='utf-8'))
    assert all(set(x)=={'input'} for x in data['test'])
    # Task loads train and test outputs in its constructor. Supply no test pairs.
    train_file=Path('train_only.json')
    train_file.write_text(json.dumps({'train':data['train'],'test':[]}),encoding='utf-8')
    t=Task(train_file.as_posix())
    t.shared_frontier=True
    t.do_constraint_acquisition=True
    t.time_limit=seconds
    t.frontier=queue.PriorityQueue()
    t.start_time=time.time()
    start=time.perf_counter()
    stop=t.initialize_frontier()
    while not stop and time.perf_counter()-start<seconds:
        stop=t.search_shared_frontier()
    if not stop:
        t.solution_apply_call=t.current_best_apply_call
        t.solution_train_error=t.current_best_score
        t.abstraction=t.current_best_abstraction
    calls=t.solution_apply_call
    abstraction=t.abstraction
    def apply(grid):
        if calls is None or abstraction is None:
            return None
        image=Image(t,grid=grid,name='replay')
        graph=getattr(image,Image.abstraction_ops[abstraction])()
        for call in calls:
            graph.apply(**call)
        output=image.undo_abstraction(graph)
        w,h=image.image_size
        return [[int(output.graph.nodes[r,c]['color']) for c in range(w)] for r in range(h)]
    train_exact=all(apply(x['input'])==x['output'] for x in data['train'])
    predictions=[apply(x['input']) for x in data['test']]
    err=t.solution_train_error
    report={'program':calls,'abstraction':abstraction,'train_exact':train_exact,'predictions':predictions,'train_error':float(err) if math.isfinite(err) else None,'search_and_replay_s':time.perf_counter()-start,'nodes_explored':t.total_nodes_explored,'frontier_expanded':t.frontier_nodes_expanded}
    result.write_text(json.dumps(report,default=lambda x:x.item() if hasattr(x,'item') else str(x),allow_nan=False),encoding='utf-8')

def run_one(source,row,task,seconds):
    start=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='arga_task_') as tmp:
        wd=Path(tmp); payload=wd/'payload.json'; result=wd/'result.json'
        payload.write_text(json.dumps(blinded(task)),encoding='utf-8')
        cmd=[sys.executable,str(Path(__file__).resolve()),'--worker',str(source),str(payload),str(result),str(seconds)]
        try:
            cp=subprocess.run(cmd,cwd=wd,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=seconds+15)
            if cp.returncode or not result.exists():
                out={'status':'error','error':cp.stderr.decode(errors='replace')[-1000:]}
            else:
                out=json.loads(result.read_text(encoding='utf-8'))
                out.update(status='completed',solved=verify(out['predictions'],task))
        except subprocess.TimeoutExpired:
            out={'status':'hard_timeout'}
    return {**row,**out,'wall_s':time.perf_counter()-start}

def main():
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=int,default=90);p.add_argument('--workers',type=int,default=4);p.add_argument('--split',choices=['development','heldout','both'],default='both');p.add_argument('--out',default='v020b_arga_report.json');p.add_argument('--self-test',action='store_true');p.add_argument('--worker',nargs=4);a=p.parse_args()
    if a.worker:
        s,i,o,t=a.worker;worker(Path(s),Path(i),Path(o),int(t));return
    if a.self_test:
        x={'train':[{'input':[[0]],'output':[[1]]}],'test':[{'input':[[2]],'output':[[3]]}]}
        assert blinded(x)['test']==[{'input':[[2]]}] and verify([[[3]]],x) and not verify([[[2]]],x) and not verify([],x)
        assert blob(b'hello\n')=='ce013625030ba8dba906f756967f9e9ca394464a'
        print('BLINDING AND BLOB SELF-TEST PASS');return
    if not 1<=a.seconds<=1800 or not 1<=a.workers<=16: p.error('invalid budget')
    import psutil
    start=time.perf_counter(); dest=Path(a.out).resolve();rows=[]
    def save():
        report={'upstream_revision':REV,'source_blobs':FILES,'seconds_per_task':a.seconds,'workers':a.workers,'rows':rows,'elapsed_s':time.perf_counter()-start}
        tmp=dest.with_suffix(dest.suffix+'.tmp');tmp.write_text(json.dumps(report,indent=2),encoding='utf-8');tmp.replace(dest)
    with tempfile.TemporaryDirectory(prefix='arga_source_') as temp:
        source=Path(temp).resolve()
        for i,(name,sha) in enumerate(FILES.items(),1):
            (source/name).write_bytes(fetch(f'https://raw.githubusercontent.com/khalil-research/ARGA-AAAI23/{REV}/{name}',sha));print(f'source {i}/{len(FILES)} elapsed={time.perf_counter()-start:.1f}s',flush=True)
        manifest=json.loads(fetch(MANIFEST));jobs=[]
        for split,records in manifest.items():
            if a.split not in (split,'both'):continue
            for row in records:
                task=json.loads(fetch(f"https://raw.githubusercontent.com/fchollet/ARC-AGI/master/data/{row['split']}/{row['id']}",row['sha']));jobs.append(({**row,'role':split},task));print(f'data {len(jobs)} elapsed={time.perf_counter()-start:.1f}s',flush=True)
        with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
            pending={pool.submit(run_one,source,row,task,a.seconds):row for row,task in jobs}
            while pending:
                done,_=cf.wait(pending,timeout=5,return_when=cf.FIRST_COMPLETED)
                for f in done:
                    row=pending.pop(f)
                    try:r=f.result()
                    except Exception as e:r={**row,'status':'error','error':type(e).__name__}
                    rows.append(r);save();print(row['id'],r['status'],r.get('solved',False),flush=True)
                elapsed=time.perf_counter()-start;eta=elapsed*len(pending)/len(rows) if rows else None
                print(f'{len(rows)}/{len(jobs)} elapsed={elapsed:.1f}s ETA={eta} CPU={psutil.cpu_percent()}% RAM={psutil.virtual_memory().percent}% solved={sum(bool(x.get("solved")) for x in rows)}',flush=True)
    save();print(dest,flush=True)
if __name__=='__main__':main()
