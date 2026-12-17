"""v0.22a: learn intervention-derived event functions from original MinAtar.
No semantic operation vocabulary, hidden simulator state, or neural training.
Run: python fuckit_v022a_events.py --workers 3 --out v022a_report.json
"""
import argparse, concurrent.futures as cf, copy, hashlib, json, os, time
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.tree import DecisionTreeClassifier
from minatar import Environment

GAMES=("breakout","asterix","space_invaders")
SEEDS=(2201,2202,2203)
A=6
ONE=np.eye(A,dtype=np.float32)
PRE=np.eye(A+1,dtype=np.float32)

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def collect(game,seed,n):
    t=time.perf_counter()
    env=Environment(game,sticky_action_prob=0.,difficulty_ramping=False)
    env.seed(seed); env.reset()
    rng=np.random.default_rng(seed+1000000)
    old=env.state().copy();last=A;age=0
    cur=[];prev=[];act=[];ys=[];term=[];rewards=[]
    for i in range(n):
        state=env.state().copy()
        cur.append(state);prev.append(old);act.append(last)
        nxt=[];done=[];rew=[];branches=[]
        for a in range(A):
            e=copy.deepcopy(env);r,d=e.act(a)
            nxt.append(e.state().copy());done.append(bool(d));rew.append(float(r));branches.append(e)
        ys.append(nxt);term.append(done);rewards.append(rew)
        chosen=int(rng.integers(A));env=branches[chosen]
        assert np.array_equal(env.state(),nxt[chosen])
        age+=1
        if done[chosen] or age>=200:
            env.reset();old=env.state().copy();last=A;age=0
        else:old=state;last=chosen
    cur=np.asarray(cur,dtype=bool);prev=np.asarray(prev,dtype=bool)
    y=np.asarray(ys,dtype=bool);last=np.asarray(act,dtype=np.int64)
    x=np.concatenate((cur.reshape(n,-1),prev.reshape(n,-1),PRE[last]),axis=1).astype(np.float32)
    delta=np.logical_xor(y,cur[:,None]).reshape(n,A,-1)
    return dict(cur=cur,prev=prev,last=last,x=x,y=y.reshape(n,A,-1),d=delta,
                seconds=time.perf_counter()-t,hash=digest(y),terminals=int(np.sum(term)),reward_sum=float(np.sum(rewards)))

def rank_features(x,y,k):
    # y: anchors x action alternatives x output bits.
    # All arms have all intervention rows. No output semantics used.
    z=x-x.mean(0);sd=np.sqrt((z*z).sum(0))
    z/=np.maximum(sd,1e-8)
    score=np.zeros((x.shape[1],y.shape[-1]),np.float32)
    for a in range(y.shape[1]):
        q=y[:,a,:].astype(np.float32);q-=q.mean(0)
        q/=np.maximum(np.sqrt((q*q).sum(0)),1e-8)
        score=np.maximum(score,np.abs(z.T@q))
    return np.argsort(-score,axis=0,kind="stable")[:k].T.copy()

def bitmodel(x,y,xt,k,depth,leaves):
    t=time.perf_counter();n,na,d=y.shape;nt=len(xt)
    features=rank_features(x,y,k)
    discovery=time.perf_counter()-t;t=time.perf_counter()
    pred=np.zeros((nt,na,d),bool);nodes=0;fit_s=0.;predict_s=0.;active=0
    action=np.tile(ONE[:na],(n,1));at=np.tile(ONE[:na],(nt,1))
    for j in range(d):
        target=y[:,:,j].ravel()
        if target.all():pred[:,:,j]=True;continue
        if not target.any():continue
        active+=1;idx=features[j]
        a=x[:,idx];b=xt[:,idx]
        if na>1:
            a=np.concatenate((np.repeat(a,na,axis=0),action),axis=1)
            b=np.concatenate((np.repeat(b,na,axis=0),at),axis=1)
        u=time.perf_counter()
        m=DecisionTreeClassifier(max_depth=depth,max_leaf_nodes=leaves,min_samples_leaf=2,random_state=0)
        m.fit(a,target);fit_s+=time.perf_counter()-u;nodes+=m.tree_.node_count
        u=time.perf_counter();pred[:,:,j]=m.predict(b).reshape(nt,na);predict_s+=time.perf_counter()-u
    return pred,dict(seconds=discovery+time.perf_counter()-t,discovery_s=discovery,fit_s=fit_s,predict_s=predict_s,nodes=nodes,active_outputs=active,dependency_hash=digest(features))

def local_features(data):
    n,h,w,c=data["cur"].shape
    arr=[]
    for f in (data["cur"],data["prev"]):
        p=np.pad(f,((0,0),(1,1),(1,1),(0,0)),constant_values=False)
        v=np.lib.stride_tricks.sliding_window_view(p,(3,3),axis=(1,2))
        arr.append(v.reshape(n,h*w,c*9))
    pos=np.array([(r,q) for r in range(h) for q in range(w)],np.float32)
    arr.extend([np.broadcast_to(pos[None],(n,h*w,2)),np.broadcast_to(PRE[data["last"]][:,None],(n,h*w,A+1))])
    return np.concatenate(arr,axis=-1).astype(np.float32)

def local_model(train,test,seed):
    start=time.perf_counter();rng=np.random.default_rng(seed)
    xx=local_features(train);xt=local_features(test)
    n,p,_=xx.shape;nt=len(xt);c=train["cur"].shape[-1]
    y=train["d"].reshape(n,A,p,c);pred=np.zeros((nt,A,p,c),bool)
    def rows(x,ids):
        q=ids//(A*p);a=(ids//p)%A;pos=ids%p
        return np.concatenate((x[q,pos],ONE[a]),axis=1)
    test_rows=rows(xt,np.arange(nt*A*p))
    nodes=0;fit_s=0.;predict_s=0.;used=0
    for j in range(c):
        z=y[:,:,:,j].ravel()
        pos=np.flatnonzero(z);neg=np.flatnonzero(~z)
        if not len(pos):continue
        if not len(neg):pred[:,:,:,j]=True;continue
        pp=rng.choice(pos,min(len(pos),15000),replace=False)
        nn=rng.choice(neg,min(len(neg),30000-len(pp)),replace=False)
        ids=np.concatenate((pp,nn));used+=len(ids)
        weights=np.concatenate((np.full(len(pp),len(pos)/len(pp)),np.full(len(nn),len(neg)/len(nn))))
        u=time.perf_counter()
        m=DecisionTreeClassifier(max_depth=16,max_leaf_nodes=512,min_samples_leaf=2,random_state=0)
        m.fit(rows(xx,ids),z[ids],sample_weight=weights);fit_s+=time.perf_counter()-u;nodes+=m.tree_.node_count
        u=time.perf_counter();pred[:,:,:,j]=m.predict(test_rows).reshape(nt,A,p);predict_s+=time.perf_counter()-u
    return pred.reshape(nt,A,-1),dict(seconds=time.perf_counter()-start,fit_s=fit_s,predict_s=predict_s,nodes=nodes,sampled_rows=used)

def metrics(delta,test):
    t=time.perf_counter();truth=test["d"];cur=test["cur"].reshape(len(delta),1,-1)
    pred=np.logical_xor(delta,cur);actual=test["y"]
    tp=int(np.count_nonzero(delta&truth));fp=int(np.count_nonzero(delta&~truth));fn=int(np.count_nonzero(~delta&truth))
    errs=np.count_nonzero(pred!=actual,axis=2)
    # Every distinct target outcome for each anchor has an oracle action (the source action).
    dist=np.count_nonzero(actual[:,:,None,:]!=pred[:,None,:,:],axis=3)
    chosen=dist.argmin(2);actual_selected=actual[np.arange(len(delta))[:,None],chosen]
    regret=np.count_nonzero(actual_selected!=actual,axis=2)
    informative=np.any(actual!=actual[:,:1,:],axis=(1,2))
    q=regret[informative];success=int(np.count_nonzero(q==0))
    return dict(exact=int(np.count_nonzero(errs==0)),n=errs.size,bit_errors=int(errs.sum()),
                bits=int(errs.size*pred.shape[-1]),tp=tp,fp=fp,fn=fn,
                f1=2*tp/max(1,2*tp+fp+fn),goal_success=success,goal_n=q.size,
                regret=int(q.sum()),prediction_hash=digest(pred),scoring_s=time.perf_counter()-t)

def case(args):
    game,seed,ntrain,ntest,folder=args
    start=time.perf_counter()
    train=collect(game,seed,ntrain);test=collect(game,seed+100000,ntest)
    n,d=train["d"].shape[0],train["d"].shape[-1]
    x,xt,y=train["x"],test["x"],train["d"];arms={};saved={}
    shared=train["seconds"]+test["seconds"]
    def add(name,p,r):
        m=metrics(p,test);saved[name]=np.packbits(p,axis=-1)
        arms[name]=dict(**r,**m,allin_s=shared+r["seconds"]+m["scoring_s"])
    u=time.perf_counter();p=np.zeros_like(test["d"]);add("persist",p,dict(seconds=time.perf_counter()-u,nodes=0))
    u=time.perf_counter();idx=cdist(xt,x,metric="hamming").argmin(1);add("nearest",y[idx],dict(seconds=time.perf_counter()-u,nodes=0))
    for k,depth,leaves in ((16,8,64),(32,12,128)):
        p,r=bitmodel(x,y,xt,k,depth,leaves);add("direct"+str(k),p,r)
    p,r=local_model(train,test,seed);add("local",p,r)
    u=time.perf_counter()
    common=np.count_nonzero(y,axis=1,keepdims=True)>A/2
    residual=np.logical_xor(y,common)
    pc,rc=bitmodel(x,common,xt,16,8,64)
    pr,rr=bitmodel(x,residual,xt,16,8,64)
    p=np.logical_xor(pc,pr)
    add("event",p,dict(seconds=time.perf_counter()-u,nodes=rc["nodes"]+rr["nodes"],common=rc,residual=rr,
                       common_changed_bits=int(common.sum()),residual_changed_bits=int(residual.sum())))
    np.savez_compressed(Path(folder)/f"{game}-{seed}.npz",**saved,truth=np.packbits(test["d"],axis=-1))
    return dict(game=game,seed=seed,shape=list(train["cur"].shape[1:]),train_anchors=n,test_anchors=len(xt),
                actions=A,train_transitions=n*A,test_transitions=len(xt)*A,shared_collection_s=shared,
                train_hash=train["hash"],test_hash=test["hash"],train_changed_bits=int(y.sum()),
                test_changed_bits=int(test["d"].sum()),train_terminals=train["terminals"],test_terminals=test["terminals"],
                identical_history_test=int(np.count_nonzero(np.min(cdist(xt,x,metric="hamming"),axis=1)==0)),
                arms=arms,wall_s=time.perf_counter()-start)

def main():
    import psutil,sklearn,scipy,platform
    ap=argparse.ArgumentParser();ap.add_argument("--workers",type=int,default=3);ap.add_argument("--train",type=int,default=600);ap.add_argument("--test",type=int,default=200);ap.add_argument("--out",default="v022a_report.json");ap.add_argument("--pred",default="v022a_predictions");ap.add_argument("--smoke",action="store_true");a=ap.parse_args()
    # Pure algebra unit test for lossless common/residual decomposition.
    y=np.random.default_rng(42).integers(0,2,(12,6,9),dtype=np.int8).astype(bool)
    c=np.count_nonzero(y,axis=1,keepdims=True)>A/2
    assert np.array_equal(y,np.logical_xor(c,np.logical_xor(y,c)))
    Path(a.pred).mkdir(parents=True,exist_ok=True)
    jobs=[(g,s,a.train,a.test,a.pred) for g in GAMES for s in SEEDS]
    if a.smoke:jobs=[(GAMES[0],SEEDS[0],30,10,a.pred)]
    start=time.perf_counter();rows=[]
    with cf.ProcessPoolExecutor(max_workers=min(a.workers,len(jobs))) as pool:
        pending={pool.submit(case,j):j for j in jobs}
        while pending:
            done,_=cf.wait(pending,timeout=5,return_when=cf.FIRST_COMPLETED)
            for f in done:
                j=pending.pop(f)
                try:r=f.result()
                except Exception as e:r=dict(game=j[0],seed=j[1],error=repr(e))
                rows.append(r);print("CASE",json.dumps(r),flush=True)
            t=time.perf_counter()-start;n=len(rows)
            print(f"progress={n}/{len(jobs)} elapsed={t:.2f}s ETA={t*(len(jobs)-n)/n if n else None} CPU={psutil.cpu_percent()}% RAM={psutil.virtual_memory().percent}%",flush=True)
            Path(a.out).write_text(json.dumps(dict(rows=rows,partial=True,wall_s=t),indent=2))
    rows.sort(key=lambda r:(r["game"],r["seed"]))
    summary={}
    for game in GAMES:
        rs=[r for r in rows if r["game"]==game and "arms" in r]
        if not rs:continue
        summary[game]={}
        for name in rs[0]["arms"]:
            aa=[r["arms"][name] for r in rs]
            sums={k:sum(v[k] for v in aa) for k in ("exact","n","tp","fp","fn","goal_success","goal_n","regret","bit_errors","bits","seconds","allin_s","nodes")}
            sums.update(exact_pct=100*sums["exact"]/sums["n"],f1_pct=200*sums["tp"]/max(1,2*sums["tp"]+sums["fp"]+sums["fn"]),goal_pct=100*sums["goal_success"]/max(1,sums["goal_n"]),mean_regret=sums["regret"]/max(1,sums["goal_n"]))
            summary[game][name]=sums
    report=dict(rows=rows,summary=summary,wall_s=time.perf_counter()-start,partial=False,config=vars(a),
                versions=dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,python=platform.python_version()),
                upstream="4241f24685622cfb52f843cab9bbcf385a53484a",failures=sum("error" in r for r in rows))
    Path(a.out).write_text(json.dumps(report,indent=2));print("V022_RESULT "+json.dumps(dict(summary=summary,wall_s=report["wall_s"],failures=report["failures"])),flush=True)
    if report["failures"]:raise SystemExit(1)
if __name__=="__main__":main()
