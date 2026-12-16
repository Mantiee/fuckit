"""v0.20a: bounded, output-blind ARGA + learned relational macro portfolio.
Python 3.10+; numpy, networkx, matplotlib, psutil. No model/API. Original source pinned.
Run: python fuckit_v020a_arga.py --budget 2 --workers 6
"""
import argparse, concurrent.futures as cf, contextlib, copy, hashlib, io, itertools
import json, os, pathlib, queue, subprocess, sys, tempfile, time, urllib.request
UPSTREAM="https://raw.githubusercontent.com/khalil-research/ARGA-AAAI23/9787bf0b8d8cf8de377345ac774a93b18a144d30/"
FILES={"ARCGraph.py":"5140dbe6b2fc7c0694db2910f4e3d87027a1ad6a",
       "image.py":"00a1c4ff58c74b956772eaa0ec344b708600308d",
       "task.py":"a2d0e89997224d25a79dd592a4f2765bd197b479",
       "priority_item.py":"5b247f6c42a8fdbb37e0b1c6defd425f09981107",
       "rules.py":"371a30ff2f155f7c4cafd9d93bb5ddde539cd3bd",
       "utils.py":"4f757c3d02cbf75f46b9cff70473c863df6855ef",
       "LICENSE":"89b273c23df7eee1931493a79950a13f899a04ed"}
SUBSETS={"augmentation":"518dacbdcb6d1a4d7a2607154f8690744545ce8b",
         "movement":"67624d4a719ea0c910a8387597facfe6f5cd3437",
         "recolor":"68bfafe1e1a0670da35e9a40059326ff8b232144"}
LIMIT=4
REPLAY_CAP=256

def blob(b): return hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()
def get(path,root,expected=None,optional=False):
    p=root/path
    if not p.exists():
        try:
            b=urllib.request.urlopen(UPSTREAM+path,timeout=20).read()
        except urllib.error.HTTPError as e:
            if optional and e.code==404:return None
            raise
        p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
    b=p.read_bytes()
    if expected and blob(b)!=expected:raise ValueError("upstream hash mismatch "+path)
    return b
def rank(s):return hashlib.sha256(("v020:"+s).encode()).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"))
def select(root):
    # ARGA lists are not split-labelled. Try each independently; deterministic order
    # per category, first four available in each split, no score or shape filtering.
    out={"training":[],"evaluation":[]}; seen=set()
    for cat,h in SUBSETS.items():
        ids=sorted(set(get("dataset/subset/"+cat+".txt",root,h).decode().split()),key=rank)
        for split in out:
            picked=0
            for name in ids:
                if (split,name) in seen:continue
                b=get("dataset/"+split+"/"+name,root,optional=True)
                if b is None:continue
                out[split].append(dict(id=name,category=cat,sha=blob(b),task=json.loads(b)))
                seen.add((split,name));picked+=1
                if picked==LIMIT:break
            if picked!=LIMIT:raise ValueError(f"{split} {cat} only {picked}")
    return out
def safe_task(d):return {"train":d["train"],"test":[{"input":p["input"],"output":p["input"]} for p in d["test"]]}
def grid(image):
    return [[int(image.graph.nodes[(r,c)]["color"]) for c in range(image.width)] for r in range(image.height)]
def replay(task,ab,calls,images):
    from image import Image
    task.abstraction=ab
    task.input_abstracted_graphs_original[ab]=[getattr(x,Image.abstraction_ops[ab])() for x in task.train_input]
    task.output_abstracted_graphs_original[ab]=[getattr(x,Image.abstraction_ops[ab])() for x in task.train_output]
    task.get_static_inserted_objects()
    result=[]
    for im in images:
        g=getattr(im,Image.abstraction_ops[ab])()
        for call in calls:g.apply(**copy.deepcopy(call))
        result.append(grid(im.undo_abstraction(g)))
    return result
def verified(task,ab,calls):
    try:return replay(task,ab,calls,task.train_input)==[grid(x) for x in task.train_output]
    except Exception:return False
def search(task,budget):
    # Upstream solve() accesses official test output and plots unconditionally.
    # Execute exactly its training-only initialization/search loop, then our
    # independent all-grid verifier. No official target in Task.
    task.shared_frontier=True;task.do_constraint_acquisition=True
    task.time_limit=budget;task.frontier=queue.PriorityQueue()
    task.start_time=time.time()
    stop=task.initialize_frontier()
    while not stop:stop=task.search_shared_frontier()
    return task.abstraction,task.solution_apply_call
def worker(req,root):
    sys.path.insert(0,str(root))
    os.environ["MPLBACKEND"]="Agg"
    from task import Task
    with tempfile.TemporaryDirectory() as td:
        old=os.getcwd();os.chdir(td)
        try:
            p=pathlib.Path(td)/"task.json";p.write_text(json.dumps(req["task"]))
            task=Task(p.as_posix())
            start=time.perf_counter();attempts=0;selected=None;kind="none"
            if req["mode"]=="search":
                ab,calls=search(task,req["budget"])
                if ab is not None and calls is not None and verified(task,ab,calls):
                    selected=(ab,calls);kind="arga"
            else:
                for ab,calls in req["programs"][:REPLAY_CAP]:
                    if time.perf_counter()-start>=req["budget"]:break
                    attempts+=1
                    if verified(task,ab,calls):
                        selected=(ab,calls);kind="macro";break
            result=dict(seconds=time.perf_counter()-start,attempts=attempts,kind=kind,
                        nodes=task.total_nodes_explored,expanded=task.frontier_nodes_expanded)
            if selected:
                ab,calls=selected
                result.update(abstraction=ab,calls=calls,train_exact=True,
                              predictions=replay(task,ab,calls,task.test_input))
            else:result.update(train_exact=False,predictions=None)
            result["seconds"]=time.perf_counter()-start
            return result
        finally:os.chdir(old)
def child():
    req=json.load(sys.stdin);root=pathlib.Path(req["root"])
    try:
        # upstream prints verbose search trace: keep stdout machine-readable
        with contextlib.redirect_stdout(io.StringIO()):
            result=worker(req,root)
        print(json.dumps(result,default=lambda x:x.value))
    except Exception as e: print(json.dumps({"error":type(e).__name__+": "+str(e),"train_exact":False,"predictions":None}))
def run_one(item,mode,budget,root,programs=None):
    req=dict(root=str(root.resolve()),task=safe_task(item["task"]),mode=mode,budget=budget,programs=programs or [])
    t=time.perf_counter()
    try:
        p=subprocess.run([sys.executable,str(pathlib.Path(__file__).resolve()),"--child"],
                         input=json.dumps(req),capture_output=True,text=True,timeout=budget+8)
        r=json.loads(p.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:r={"error":"hard_timeout","train_exact":False,"predictions":None}
    except Exception as e:r={"error":str(e),"train_exact":False,"predictions":None}
    r["wall_s"]=time.perf_counter()-t
    # Gold is read only here, after child returns.
    r["solved"]=r.get("predictions")==[p["output"] for p in item["task"]["test"]]
    return {"id":item["id"],"category":item["category"],"sha":item["sha"],**r}
def batch(items,mode,budget,root,workers,programs=None):
    import psutil
    start=time.perf_counter();out=[None]*len(items)
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(run_one,x,mode,budget,root,programs):i for i,x in enumerate(items)}
        while pending:
            done,_=cf.wait(pending,timeout=5,return_when=cf.FIRST_COMPLETED)
            for f in done:
                i=pending.pop(f);out[i]=f.result()
            elapsed=time.perf_counter()-start;n=len(items)-len(pending)
            print(f"{mode}: {n}/{len(items)} elapsed={elapsed:.2f}s ETA={elapsed*(len(items)-n)/n if n else None} CPU={psutil.cpu_percent()}% RAM={psutil.virtual_memory().percent}%",flush=True)
    return out,time.perf_counter()-start
def skeleton(x,key=""):
    # only integer color/size/degree literals become holes; structural keys,
    # booleans, enum directions and binding operator names are immutable.
    if isinstance(x,dict):return {k:skeleton(v,k) for k,v in x.items()}
    if isinstance(x,list):return [skeleton(v,key) for v in x]
    if type(x) is int and key in ("color","size","degree"):return {"$hole":key}
    return x
def holes(template,concrete,vals):
    if isinstance(template,dict) and set(template)=={"$hole"}:
        vals.append(concrete);return
    if isinstance(template,dict):
        for k in sorted(template):holes(template[k],concrete[k],vals)
    elif isinstance(template,list):
        for a,b in zip(template,concrete):holes(a,b,vals)
def instantiate(template,values):
    if isinstance(template,dict) and set(template)=={"$hole"}:return next(values)
    if isinstance(template,dict):return {k:instantiate(template[k],values) for k in sorted(template)}
    if isinstance(template,list):return [instantiate(x,values) for x in template]
    return template
def learn(dev):
    t=time.perf_counter();concrete={};groups={}
    for r in dev:
        if not r.get("train_exact"):continue
        seq=r.get("calls") or []
        for n in (1,2,3):
            for i in range(len(seq)-n+1):
                calls=seq[i:i+n];ab=r["abstraction"];key=canonical([ab,calls])
                concrete.setdefault(key,{"program":[ab,calls],"support":set()})["support"].add(r["id"])
                if n<2:continue
                sk=skeleton(calls);v=[];holes(sk,calls,v)
                if not v:continue
                k=canonical([ab,sk]);g=groups.setdefault(k,{"ab":ab,"skeleton":sk,"examples":[],"support":set()})
                g["examples"].append(v);g["support"].add(r["id"])
    exact=[v["program"] for k,v in sorted(concrete.items(),key=lambda p:(-len(p[1]["support"]),p[0]))]
    generalized=[];templates=[];seen=set(concrete)
    for k,g in sorted(groups.items(),key=lambda p:(-len(p[1]["support"]),p[0])):
        if len(g["support"])<2:continue
        vs=g["examples"];dims=len(vs[0])
        domains=[sorted(set(v[i] for v in vs)) for i in range(dims)]
        # observed equality constraints preserved across all training instances
        eq=[(i,j) for i in range(dims) for j in range(i) if all(v[i]==v[j] for v in vs)]
        if all(len(d)==1 for d in domains):continue
        templates.append(dict(ab=g["ab"],skeleton=g["skeleton"],support=sorted(g["support"]),domains=domains,equalities=eq))
        for v in itertools.islice(itertools.product(*domains),REPLAY_CAP):
            if any(v[i]!=v[j] for i,j in eq):continue
            p=[g["ab"],instantiate(g["skeleton"],iter(v))];k=canonical(p)
            if k not in seen:seen.add(k);generalized.append(p)
    return dict(concrete=exact[:REPLAY_CAP],generalized=generalized[:REPLAY_CAP],templates=templates,seconds=time.perf_counter()-t)
def selftest():
    a={"filters":["filter_by_color"],"filter_params":[{"color":1,"exclude":False}],"transformation":["update_color"],"transformation_params":[{"color":2}]}
    b=copy.deepcopy(a);b["filter_params"][0]["color"]=3;b["transformation_params"][0]["color"]=4
    dev=[dict(id="a",train_exact=True,abstraction="nbccg",calls=[a,a]),dict(id="b",train_exact=True,abstraction="nbccg",calls=[b,b])]
    l=learn(dev);assert len(l["templates"])==1 and len(l["generalized"])==2,l
    assert safe_task({"train":[],"test":[{"input":[[1]],"output":[[2]]}]})["test"][0]["output"]==[[1]]
    print("macro and target isolation self-test passed",flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--budget",type=float,default=2);p.add_argument("--workers",type=int,default=6)
    p.add_argument("--root",default="v020_arga_upstream");p.add_argument("--out",default="v020a_report.json");p.add_argument("--self-test",action="store_true");p.add_argument("--child",action="store_true");a=p.parse_args()
    if a.child:return child()
    selftest()
    if a.self_test:return
    start=time.perf_counter();root=pathlib.Path(a.root).resolve()
    for f,h in FILES.items():get(f,root,h)
    sets=select(root);setup=time.perf_counter()-start
    dev,devwall=batch(sets["training"],"search",a.budget,root,a.workers)
    lib=learn(dev);print("FROZEN LIBRARY",len(lib["concrete"]),len(lib["generalized"]),len(lib["templates"]),flush=True)
    base,basewall=batch(sets["evaluation"],"search",a.budget,root,a.workers)
    # Portfolio is evaluated offline on the same baseline predictions; only
    # exact-demo-consistent replay is allowed to replace a baseline prediction.
    # No gold-based selection. Concrete and macro arms charged shared dev cost.
    concrete,cwall=batch(sets["evaluation"],"replay",a.budget,root,a.workers,lib["concrete"])
    macro,mwall=batch(sets["evaluation"],"replay",a.budget,root,a.workers,(lib["generalized"]+lib["concrete"])[:REPLAY_CAP])
    def choose(b,r):return r if r.get("train_exact") else b
    c=[choose(b,r) for b,r in zip(base,concrete)];m=[choose(b,r) for b,r in zip(base,macro)]
    def score(rs):return sum(r["solved"] for r in rs)
    summary=dict(n=len(base),baseline=score(base),concrete=score(c),macro=score(m),
                 macro_gains=[b["id"] for b,x in zip(base,m) if not b["solved"] and x["solved"]],
                 macro_losses=[b["id"] for b,x in zip(base,m) if b["solved"] and not x["solved"]],
                 baseline_wall_s=basewall,concrete_allin_wall_s=devwall+lib["seconds"]+basewall+cwall,
                 macro_allin_wall_s=devwall+lib["seconds"]+basewall+mwall)
    report=dict(summary=summary,library=lib,dev=dev,base=base,concrete=concrete,macro=macro,
                setup_s=setup,wall_s=time.perf_counter()-start,upstream=UPSTREAM,budget=a.budget,workers=a.workers)
    pathlib.Path(a.out).write_text(json.dumps(report,indent=2));print("V020_RESULT "+json.dumps(summary),flush=True)
if __name__=="__main__":main()
