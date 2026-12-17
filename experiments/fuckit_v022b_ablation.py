"""v0.22b fresh Asterix seeds; test majority-event factorization against stronger controls."""
import argparse, concurrent.futures as cf, json, time
from pathlib import Path
import numpy as np
from fuckit_v022a_events import collect, bitmodel, local_model, metrics, cdist
SEEDS=(2211,2212,2213,2214,2215)
A=6

def subset(d,mask):
    return {k:v[mask] if isinstance(v,np.ndarray) and len(v)==len(mask) else v for k,v in d.items()}

def case(arg):
    seed,ntrain,ntest,folder=arg; t=time.perf_counter()
    train=collect("asterix",seed,ntrain); test=collect("asterix",seed+100000,ntest)
    x,xt,y=train["x"],test["x"],train["d"]
    d=cdist(xt,x,metric="hamming");novel=d.min(1)>0
    novel_test=subset(test,novel); assert novel.any()
    shared=train["seconds"]+test["seconds"]; arms={}; saved={}
    def add(name,p,r):
        all_=metrics(p,test);new=metrics(p[novel],novel_test)
        arms[name]=dict(**r,full=all_,novel=new,allin_s=shared+r["seconds"]+all_["scoring_s"]+new["scoring_s"])
        saved[name]=np.packbits(p,axis=-1)
    u=time.perf_counter();i=cdist(xt,x,metric="hamming").argmin(1)
    add("nearest",y[i],dict(seconds=time.perf_counter()-u,nodes=0))
    for k,depth,leaves in ((16,8,64),(32,12,128)):
        p,r=bitmodel(x,y,xt,k,depth,leaves);add("direct"+str(k),p,r)
    p,r=local_model(train,test,seed);add("local",p,r)
    u=time.perf_counter();pred=[];rs=[]
    for a in range(A):
        p,r=bitmodel(x,y[:,a:a+1],xt,16,8,64);pred.append(p);rs.append(r)
    p=np.concatenate(pred,axis=1);add("per_action",p,dict(seconds=time.perf_counter()-u,nodes=sum(r["nodes"] for r in rs),parts=rs))
    for name in ("pivot","event"):
        u=time.perf_counter()
        common=y[:,:1] if name=="pivot" else np.count_nonzero(y,axis=1,keepdims=True)>A/2
        residual=np.logical_xor(y,common)
        pc,rc=bitmodel(x,common,xt,16,8,64);pr,rr=bitmodel(x,residual,xt,16,8,64)
        add(name,np.logical_xor(pc,pr),dict(seconds=time.perf_counter()-u,nodes=rc["nodes"]+rr["nodes"],common=rc,residual=rr))
    np.savez_compressed(Path(folder)/f"asterix-{seed}.npz",**saved,truth=np.packbits(test["d"],axis=-1),novel=novel)
    return dict(seed=seed,shape=list(test["cur"].shape[1:]),train_anchors=ntrain,test_anchors=ntest,novel_anchors=int(novel.sum()),shared_collection_s=shared,
                train_hash=train["hash"],test_hash=test["hash"],arms=arms,wall_s=time.perf_counter()-t)

def main():
    import psutil
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=3);p.add_argument("--out",default="v022b_report.json");p.add_argument("--pred",default="v022b_predictions");a=p.parse_args()
    Path(a.pred).mkdir(parents=True,exist_ok=True)
    t=time.perf_counter();rows=[]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        pending={pool.submit(case,(s,600,400,a.pred)):s for s in SEEDS}
        while pending:
            done,_=cf.wait(pending,timeout=5,return_when=cf.FIRST_COMPLETED)
            for f in done:
                seed=pending.pop(f)
                try:r=f.result()
                except Exception as e:r=dict(seed=seed,error=repr(e))
                rows.append(r);print("CASEB",json.dumps(r),flush=True)
            dt=time.perf_counter()-t;n=len(rows)
            print(f"progress={n}/{len(SEEDS)} elapsed={dt:.2f}s ETA={dt*(len(SEEDS)-n)/n if n else None} CPU={psutil.cpu_percent()}% RAM={psutil.virtual_memory().percent}%",flush=True)
            Path(a.out).write_text(json.dumps(dict(rows=rows,partial=True),indent=2))
    rows.sort(key=lambda r:r["seed"]);good=[r for r in rows if "arms" in r];summary={}
    if good:
        for name in good[0]["arms"]:
            aa=[r["arms"][name] for r in good]
            entry={k:sum(v[k] for v in aa) for k in ("seconds","allin_s","nodes")}
            for s in ("full","novel"):
                bb=[v[s] for v in aa];q={k:sum(v[k] for v in bb) for k in ("exact","n","tp","fp","fn","goal_success","goal_n","regret")}
                q.update(exact_pct=100*q["exact"]/q["n"],f1_pct=200*q["tp"]/max(1,2*q["tp"]+q["fp"]+q["fn"]),goal_pct=100*q["goal_success"]/max(1,q["goal_n"]),mean_regret=q["regret"]/max(1,q["goal_n"]));entry[s]=q
            summary[name]=entry
    report=dict(rows=rows,summary=summary,wall_s=time.perf_counter()-t,failures=len(rows)-len(good),partial=False)
    Path(a.out).write_text(json.dumps(report,indent=2));print("V022B_RESULT "+json.dumps({k:v for k,v in report.items() if k!="rows"}),flush=True)
    if report["failures"]:raise SystemExit(1)
if __name__=="__main__":main()
