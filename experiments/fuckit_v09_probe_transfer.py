"""Falsification of cross-device disagreement-probe transfer; see preregistered spec."""
import argparse
from collections import deque
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
import urllib.request

REV = "bba19eb5f5b0b2bd918e77bb64661a2005aee9a1"
MODELS = {
    "CC2650": "ba22321ea29c12d84bcd942b33f586e21f2d6a8d",
    "nRF52832": "de5d18d4eb28316865a2d1c63979c704d0257c00",
    "CC2640R2-no-feature-req": "767cc38730e2be81d0924332a4aface793dca45a",
    "CYW43455": "0c76a1d82a5cd628b5b89ce9be7037ee73121f53",
}
ARMS = ("scratch", "adaptive", "coverage", "characterization", "culture")
SEEDS = (901, 902, 903)
BUDGET = 48
LIMIT = 600


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def blob_sha(data):
    return hashlib.sha1(("blob %d\0" % len(data)).encode()+data).hexdigest()


def acquire_models(folder):
    folder.mkdir(exist_ok=True)
    for name, sha in MODELS.items():
        p = folder / (name+".dot")
        if not p.exists():
            url = "https://raw.githubusercontent.com/DES-Lab/AALpy/"+REV+"/DotModels/Bluetooth/"+name+".dot"
            with urllib.request.urlopen(url, timeout=15) as response:
                raw = response.read()
            if blob_sha(raw) != sha:
                raise RuntimeError("Unexpected upstream model hash "+name)
            p.write_bytes(raw)
        if blob_sha(p.read_bytes()) != sha:
            raise RuntimeError("Invalid cached model "+name)


def access_words(model, alphabet):
    seen = {model.initial_state: ()}
    queue = deque([model.initial_state])
    while queue:
        s = queue.popleft()
        for a in alphabet:
            nxt = s.transitions[a]
            if nxt not in seen:
                seen[nxt] = seen[s]+(a,)
                queue.append(nxt)
    return list(seen.values())


def prestate(model, word):
    s = model.initial_state
    for a in word[:-1]:
        s = s.transitions[a]
    return s


def distinguish(s, t, alphabet):
    """Shortest output-disagreeing word, or None if behavior agrees."""
    queue = deque([(s,t,())])
    seen = {(s,t)}
    while queue:
        s,t,prefix = queue.popleft()
        for a in alphabet:
            w = prefix+(a,)
            if s.output_fun[a] != t.output_fun[a]:
                return w
            pair = (s.transitions[a],t.transitions[a])
            if pair not in seen:
                seen.add(pair)
                queue.append((*pair,w))
    return None


def output_trace(s, word):
    trace = []
    for a in word:
        trace.append(s.output_fun[a])
        s = s.transitions[a]
    return tuple(trace)


def compile_probes(refs, target_alphabet, arm):
    # Source models only; target input alphabet is public interface information.
    alphabet = tuple(sorted(set(target_alphabet).intersection(
        *(set(m.get_input_alphabet()) for m in refs))))
    starts = [(i,s) for i,m in enumerate(refs) for s in sorted(m.states,key=lambda s:str(s.state_id))]
    pairs = list(itertools.combinations(range(len(starts)),2))
    pool = {w+(a,) for m in refs for w in access_words(m,alphabet) for a in alphabet}
    for i,j in pairs:
        w = distinguish(starts[i][1],starts[j][1],alphabet)
        if w and len(w)<=BUDGET:
            pool.add(w)
    pool = sorted(w for w in pool if len(w)<=BUDGET)
    features = {}
    for w in pool:
        a = w[-1]
        if arm == "coverage":
            f = {(i,prestate(m,w).state_id,a) for i,m in enumerate(refs)}
        else:
            traces = [output_trace(s,w) for _,s in starts]
            f = {(i,j) for i,j in pairs if traces[i]!=traces[j]
                 and ((starts[i][0]==starts[j][0]) if arm=="characterization"
                      else (starts[i][0]!=starts[j][0]))}
        features[w]=f
    covered=set()
    selected=[]
    remaining=BUDGET
    while remaining:
        valid=[w for w in pool if w not in selected and len(w)<=remaining
               and features[w]-covered]
        if not valid:
            break
        w=min(valid,key=lambda w:(-len(features[w]-covered)/(1+len(w)),len(w),w))
        covered.update(features[w])
        selected.append(w)
        remaining-=len(w)
    return selected,{"pool":len(pool),"feature_count":len(covered),
        "source_start_states":len(starts),"shared_alphabet":list(alphabet)}


def run_worker(folder, name, seed, arm, result_path):
    started = time.perf_counter()
    cpu_start = time.process_time()
    import importlib.metadata as md
    from aalpy.utils import load_automaton_from_file, bisimilar
    from aalpy.base import SUL, Oracle
    from aalpy.learning_algs import run_Lsharp, run_adaptive_Lsharp
    from aalpy.oracles import RandomWpMethodEqOracle
    assert md.version("aalpy") == "2.0.0", "Unexpected library version"
    target = load_automaton_from_file(str(folder/(name+".dot")), automaton_type="mealy")
    alphabet = sorted(target.get_input_alphabet())
    refs = [] if arm=="scratch" else [
        load_automaton_from_file(str(folder/(n+".dot")), automaton_type="mealy")
        for n in MODELS if n!=name]
    loading_s = time.perf_counter()-started
    class MeteredSUL(SUL):
        def __init__(self):
            super().__init__()
            self.physical_steps=0
            self.physical_resets=0
        def pre(self):
            self.physical_resets+=1
            target.reset_to_initial()
        def step(self, letter=None):
            self.physical_steps+=1
            return target.step(letter)
        def post(self):
            pass
    sul = MeteredSUL()
    t = time.perf_counter()
    probes,meta=compile_probes(refs,alphabet,arm) if arm in ("coverage","characterization","culture") else ([],{})
    compile_s=time.perf_counter()-t
    assert sum(map(len,probes))<=BUDGET
    random.seed(seed)
    delegate=RandomWpMethodEqOracle(alphabet,sul,min_length=1,expected_length=6,num_tests=250)

    class OneShotProbeOracle(Oracle):
        # Same wrapper for all arms, including empty probe list.
        # Consume probes once; a mismatch is a real observed counterexample.
        def __init__(self):
            super().__init__(alphabet,sul)
            self.probes=deque(probes)
            self.probe_steps=0
            self.probe_resets=0
            self.probe_seconds=0.
            self.probe_counterexamples=0

        def find_cex(self,hypothesis):
            while self.probes:
                w=self.probes.popleft()
                t0=time.perf_counter()
                self.reset_hyp_and_sul(hypothesis)
                self.probe_resets+=1
                try:
                    for j,a in enumerate(w):
                        actual=self.sul.step(a)
                        predicted=hypothesis.step(a)
                        self.num_steps+=1
                        self.probe_steps+=1
                        if actual!=predicted:
                            self.probe_counterexamples+=1
                            return w[:j+1]
                finally:
                    self.sul.post()
                    self.probe_seconds+=time.perf_counter()-t0
            delegate.sul=self.sul
            q,s=delegate.num_queries,delegate.num_steps
            result=delegate.find_cex(hypothesis)
            self.num_queries+=delegate.num_queries-q
            self.num_steps+=delegate.num_steps-s
            return result

    oracle=OneShotProbeOracle()
    options=dict(automaton_type="mealy",extension_rule="SepSeq",separation_rule="ADS",
        max_learning_rounds=100,return_data=True,print_level=0,cache_and_non_det_check=True)
    t = time.perf_counter()
    if arm=="scratch":
        learned, info=run_Lsharp(alphabet,sul,oracle,**options)
    else:
        learned, info=run_adaptive_Lsharp(alphabet,sul,refs,oracle,**options,
            rebuilding=True,state_matching="Approximate")
    learning_s = time.perf_counter()-t
    # Ground-truth target model is used ONLY by this offline checker after learning ends.
    t = time.perf_counter()
    exact = bool(bisimilar(learned,target))
    audit_s = time.perf_counter()-t
    result=dict(target=name,seed=seed,arm=arm,status="complete",exact=exact,
        target_states=len(target.states),learned_states=len(learned.states),
        physical_steps=sul.physical_steps,physical_resets=sul.physical_resets,
        cost=sul.physical_steps+sul.physical_resets,probe_steps=oracle.probe_steps,probe_resets=oracle.probe_resets,probe_counterexamples=oracle.probe_counterexamples,
        probes=[list(w) for w in probes],probe_metadata=meta,
        loading_seconds=loading_s,compile_seconds=compile_s,probe_seconds=oracle.probe_seconds,
        learning_seconds=learning_s,audit_seconds=audit_s,
        worker_seconds=time.perf_counter()-started,cpu_seconds=time.process_time()-cpu_start,
        learning_info={k:v for k,v in info.items() if isinstance(v,(str,int,float,bool,type(None)))},
        revision=REV,aalpy=md.version("aalpy"),python=sys.version.split()[0])
    dump(result_path,result)


def self_test():
    from types import SimpleNamespace
    class State:
        def __init__(self,ident):
            self.state_id=ident
            self.transitions={}
            self.output_fun={}
    def model(out):
        s,t=State("s"),State("t")
        s.transitions={"a":t,"b":s}; t.transitions={"a":t,"b":s}
        s.output_fun={"a":out,"b":0};t.output_fun={"a":0,"b":0}
        return SimpleNamespace(initial_state=s,states=[s,t],get_input_alphabet=lambda:["a","b"])
    refs=[model(0),model(1),model(2)]
    a,m=compile_probes(refs,["a","b"],"culture")
    b,n=compile_probes(refs,["a","b"],"coverage")
    # b resets either state to s; a then distinguishes all 12 cross-model pairs.
    # The single-letter a distinguishes only 7 cross-model pairs.
    assert a==[("b","a")] and m["feature_count"]==12, (a,m)
    assert b==[("a",),("b",),("a","a"),("a","b")] and n["feature_count"]==12, (b,n)
    d,p=compile_probes(refs,["a","b"],"characterization")
    assert d==[("a",)] and p["feature_count"]==2, (d,p)
    assert all(sum(map(len,words))<=BUDGET for words in (a,b,d))
    assert compile_probes(refs,["a","b"],"culture")[0]==a
    print("PROBE COMPILER SELF-TEST PASS",flush=True)


def evaluate(results):
    by={(r["target"],r["seed"],r["arm"]):r for r in results}
    relevant=("adaptive","coverage","characterization","culture")
    complete=all(by.get((n,s,a),{}).get("exact") is True
                 for n in MODELS for s in SEEDS for a in relevant)
    folds={}
    if complete:
        for n in MODELS:
            costs={a:statistics.median(by[n,s,a]["cost"] for s in SEEDS) for a in relevant}
            folds[n]={"median_interaction_cost":costs,
                "gain_vs_adaptive":costs["adaptive"]/max(1,costs["culture"]),
                "gain_vs_coverage":costs["coverage"]/max(1,costs["culture"]),
                "gain_vs_characterization":costs["characterization"]/max(1,costs["culture"])}
        med_time={a:statistics.median(by[n,s,a]["worker_seconds"]
                     for n in MODELS for s in SEEDS) for a in relevant}
        passed=all(min(f["gain_vs_adaptive"],f["gain_vs_coverage"],f["gain_vs_characterization"])>=2 for f in folds.values())
        passed=passed and med_time["culture"]<=min(med_time["adaptive"],med_time["coverage"],med_time["characterization"])
        return dict(status="REPLICATE_ON_INDEPENDENT_FAMILIES" if passed else "NO_GO_SCALE",
                    folds=folds,median_worker_seconds=med_time)
    return dict(status="INCONCLUSIVE",folds=folds)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--worker",nargs=3)
    parser.add_argument("--folder",type=Path)
    parser.add_argument("--result",type=Path)
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.worker:
        name,seed,arm=args.worker
        run_worker(args.folder,name,int(seed),arm,args.result)
        return
    self_test()
    start=time.monotonic()
    out=(Path("fuckit_v09_probe_runs")/time.strftime("%Y%m%d_%H%M%S")).resolve()
    out.mkdir(parents=True,exist_ok=False)
    folder=out/"models"
    acquire_models(folder)
    acquisition_wall=time.monotonic()-start
    jobs=[(n,s,a) for n in MODELS for s in SEEDS for a in ARMS]
    # Balanced deterministic job order. No run outcome changes subsequent jobs.
    random.Random(1901).shuffle(jobs)
    workers=min(6,os.cpu_count() or 1)
    pending=list(jobs)
    running={}
    results=[]
    try:
        import psutil
        psutil.cpu_percent()
    except ImportError:
        psutil=None
    last=-5.
    try:
        while pending or running:
            elapsed=time.monotonic()-start
            if elapsed>=LIMIT:
                break
            while pending and len(running)<workers:
                name,seed,arm=pending.pop(0)
                stem=f"{name}_{seed}_{arm}"
                result=out/(stem+".json")
                logfile=out/(stem+".log")
                log=logfile.open("w",encoding="utf-8")
                cmd=[sys.executable,"-u",str(Path(__file__).resolve()),"--worker",
                    name,str(seed),arm,"--folder",str(folder),"--result",str(result)]
                p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,
                    env={**os.environ,"PYTHONHASHSEED":str(seed),"PYTHONUTF8":"1"})
                running[p]=(name,seed,arm,result,log,logfile)
            for p,job in list(running.items()):
                if p.poll() is None:
                    continue
                name,seed,arm,result,log,logfile=job
                log.close()
                del running[p]
                if p.returncode==0 and result.exists():
                    r=json.loads(result.read_text(encoding="utf-8"))
                else:
                    r=dict(target=name,seed=seed,arm=arm,status="error",exact=False,returncode=p.returncode)
                    print("ERROR",name,seed,arm,logfile.read_text(encoding="utf-8",errors="replace")[-1200:],flush=True)
                results.append(r)
                print(f"{len(results)}/{len(jobs)} {name} {seed} {arm} exact={r.get('exact')} cost={r.get('cost')} time={r.get('worker_seconds')}",flush=True)
            if elapsed-last>=5:
                cpu=psutil.cpu_percent() if psutil else None
                ram=psutil.virtual_memory().percent if psutil else None
                eta=(elapsed-acquisition_wall)*(len(jobs)-len(results))/len(results) if results else None
                print(f"elapsed={elapsed:.1f}s remaining_budget={max(0,LIMIT-elapsed):.1f}s completed={len(results)}/{len(jobs)} workers={len(running)} ETA={eta} CPU={cpu}% RAM={ram}%",flush=True)
                last=elapsed
            time.sleep(.1)
    finally:
        for p,(name,seed,arm,result,log,logfile) in running.items():
            if p.poll() is None:
                p.kill()
            p.wait()
            log.close()
            results.append(dict(target=name,seed=seed,arm=arm,status="timeout",exact=False))
        for name,seed,arm in pending:
            results.append(dict(target=name,seed=seed,arm=arm,status="not_run",exact=False))
    result=dict(revision=REV,model_blob_shas=MODELS,model_download_seconds=acquisition_wall,
        wall_seconds=time.monotonic()-start,workers=workers,results=results,**evaluate(results))
    dump(out/"report.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="results"},indent=2),flush=True)
    print("Report:",out/"report.json",flush=True)


if __name__=="__main__":
    main()
