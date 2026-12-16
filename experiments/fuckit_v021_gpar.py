"""v0.21 GPAR native qualification and pretrained planning-program transfer.
Run on Linux with pinned upstream compiled main.bin and validator.bin.
"""
import argparse, concurrent.futures as cf, hashlib, itertools, json, os, re, subprocess, sys, time
from pathlib import Path
IDS="6aa20dc0 39e1d7f9 8d510a79 6c434453 a1570a43 3c9b0459 dc433765 4093f84a 25d8a9c8 e509e548 0d3d703e 7447852a".split()
PIN="e04b5de77d4121abdf293884a1e758c154f1fd31"
PREF="none cc4 cc4_background_removed_corner_check cc4_background_removed_edge_check cc4_black_removed vcc4_background_removed cc8".split()
PTR={"no":"node","co":"color","mo":"move-direction"}
LIT=re.compile(r"\b(?:color|size)-\d+\b")
PIX=re.compile(r"\(\s+pixel-color\(pixel(\d+)-(\d+),color-(\d+)\)\s+=\s+1\s+\)")
def sha(b):return hashlib.sha256(b).hexdigest()
def run(cmd,cwd,timeout):
    t=time.monotonic()
    try:
        p=subprocess.run([str(x) for x in cmd],cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",timeout=timeout)
        return dict(rc=p.returncode,seconds=time.monotonic()-t,output=p.stdout[-10000:])
    except subprocess.TimeoutExpired as e:
        return dict(rc=None,seconds=time.monotonic()-t,output="TIMEOUT")
def lines(text):return tuple(m.group(1).strip() for m in re.finditer(r"^\d+\.\s+(.+)$",text,re.M))
def pointers(seq):
    p=sorted(set(re.findall(r"\b(?:no|co|mo)\d+\b","\n".join(seq))),key=lambda s:(list(PTR).index(s[:2]),int(s[2:])))
    return ",".join(x+":"+PTR[x[:2]] for x in p)
def key(p):return (p["ab"],p["ptr"],tuple(p["seq"]))
def skeleton(seq):
    v=[];names={}
    def sub(m):
        x=m.group();typ=x.split("-")[0]
        if x not in names:names[x]=len(v);v.append(x)
        return "$"+typ+str(names[x])+"$"
    return tuple(LIT.sub(sub,x) for x in seq),v
def learn(root):
    t=time.monotonic();records=[];groups={};concrete={}
    for f in sorted((root/"ARC-Solutions/Training_Accuracy").iterdir()):
        if not f.is_file() or f.name in IDS:continue
        txt=f.read_text();seq=lines(txt);m=re.search(r"/([^/]+)_training_PGP_",txt)
        if not seq or seq[-1]!="end" or not m:continue
        p=dict(id=f.name,ab=m[1],ptr=pointers(seq),seq=seq,sha=sha(txt.encode()))
        if not p["ptr"]:continue
        records.append(dict(**p,reported_s=float(re.search(r"Total time: ([\d.]+)",txt)[1])))
        concrete.setdefault(key(p),p)
        sk,values=skeleton(seq)
        if values:
            g=groups.setdefault((p["ab"],p["ptr"],sk),[]);g.append((p["id"],values))
    templates=[]
    for (ab,ptr,sk),vs in groups.items():
        if len({x[0] for x in vs})<2:continue
        templates.append(dict(ab=ab,ptr=ptr,seq=sk,support=[x[0] for x in vs],examples=[x[1] for x in vs]))
    templates.sort(key=lambda t:(-len(t["support"]),len(t["seq"]),t["ab"],t["seq"]))
    return dict(records=records,concrete=sorted(concrete.values(),key=lambda p:(len(p["seq"]),p["id"])),templates=templates,seconds=time.monotonic()-t,teacher_reported_seconds=sum(r["reported_s"] for r in records))
def gen(root,work,id,task,tag):
    folder=work/tag/id;folder.mkdir(parents=True,exist_ok=True)
    data=folder/"json";data.mkdir(exist_ok=True)
    (data/(id+".json")).write_text(json.dumps(task))
    listing=folder/"ids.txt";listing.write_text(id+".json\n")
    dest=folder/"pddl";dest.mkdir(exist_ok=True)
    r=run([sys.executable,"main.py","--problem",data,"--out_dir",dest,"--type",listing],root/"ARC-PDDL",60)
    return dest/id,r
def folder(path,ab,split):return str(path/(ab+"_"+split))+"/"
def full_goals(path,ab,split,pairs):
    # Reject goal encodings that do not exactly cover all target pixels or resize.
    for i,p in enumerate(pairs,1):
        a,b=p["input"],p["output"]
        if len(a)!=len(b) or len(a[0])!=len(b[0]):return False
        f=path/(ab+"_"+split)/(str(i)+".txt")
        if not f.exists():return False
        s=f.read_text().split("GOAL:",1)
        if len(s)!=2:return False
        got=[(int(r),int(c),int(v)) for r,c,v in PIX.findall(s[1])]
        want=[(r,c,v) for r,row in enumerate(b) for c,v in enumerate(row)]
        if sorted(got)!=sorted(want):return False
    return True
def validate(root,work,path,p,split,pairs,timeout=1.5):
    ab=p["ab"]
    if not full_goals(path,ab,split,pairs):return dict(ok=False,seconds=0,reason="incomplete pixel goal/shape")
    # each task has own program path; no official test PDDL during choice
    prog=work/("verify-"+path.name+".prog")
    prog.write_text("".join(f"{i}. {l}\n" for i,l in enumerate(p["seq"])))
    r=run([root/"ARC-Planner/validator.bin",prog,folder(path,ab,split),p["ptr"]],root/"ARC-Planner",timeout)
    r["ok"]=r["rc"]==0 and "[INFO] GOAL ACHIEVED!" in r["output"] and r["output"].count(" SOLVED!") == len(pairs)
    return r
def baseline(root,work,path,task):
    t=time.monotonic();rows=[];selected=None
    available=[p.name[:-9] for p in path.glob("*_training") if (p/"domain.txt").exists()]
    ordered=[x for x in PREF if x in available]+sorted(set(available)-set(PREF))
    for ptr in ("no1:node","no1:node,no2:node"):
        for ab in ordered:
            remaining=20-(time.monotonic()-t)
            if remaining<=0:break
            if not full_goals(path,ab,"training",task["train"]):continue
            rr=run([root/"ARC-Planner/main.bin","PGP","3","1",ptr,folder(path,ab,"training"),folder(path,ab,"testing"),"hp","hln"],root/"ARC-Planner",min(2,remaining))
            seq=lines(rr["output"]);p=dict(ab=ab,ptr=ptr,seq=seq)
            row={k:v for k,v in rr.items() if k!="output"};row.update(ab=ab,ptr=ptr,found=bool(seq and seq[-1]=="end"),tail=rr["output"][-500:])
            rows.append(row)
            if row["found"]:
                v=validate(root,work,path,p,"training",task["train"])
                row["verify"]=v
                if v["ok"]:selected=p;break
        if selected or time.monotonic()-t>=20:break
    return dict(program=selected,attempts=rows,seconds=time.monotonic()-t)
def candidates(path,task,lib):
    # Values from demonstrations only. Color values from both input/output demos;
    # size values from training object declarations, not test or gold.
    colors=sorted({f"color-{v}" for p in task["train"] for k in ("input","output") for row in p[k] for v in row})
    seen={key(p) for p in lib["concrete"]}
    out=[]
    for g in lib["templates"]:
        ab=g["ab"];d=path/(ab+"_training")
        if not (d/"domain.txt").exists():continue
        sizes=sorted(set(re.findall(r"\bsize-\d+\b","\n".join(f.read_text() for f in d.glob("[0-9]*.txt")))))
        holes=sorted(set(re.findall(r"\$(?:color|size)\d+\$","\n".join(g["seq"]))))
        domains=[colors if h.startswith("$color") else sizes for h in holes]
        for values in itertools.islice(itertools.product(*domains),128):
            # same learned literal always mapped to same value; distinct learned
            # literals of same type remain distinct (injective typed binding).
            if len(set(values))!=len(values):continue
            s=g["seq"]
            for h,v in zip(holes,values):s=tuple(x.replace(h,v) for x in s)
            p=dict(ab=ab,ptr=g["ptr"],seq=s,support=g["support"])
            if key(p) not in seen:seen.add(key(p));out.append(p)
            if len(out)>=128:return out
    return out
def replay(root,work,path,task,programs):
    t=time.monotonic();attempts=0;selected=None;checks=[]
    for p in programs:
        if attempts>=128 or time.monotonic()-t>=10:break
        if not (path/(p["ab"]+"_training")/"domain.txt").exists():continue
        attempts+=1;v=validate(root,work,path,p,"training",task["train"])
        checks.append(dict(ok=v["ok"],seconds=v["seconds"],ab=p["ab"]))
        if v["ok"]:selected=p;break
    return dict(program=selected,attempts=attempts,checks=checks,seconds=time.monotonic()-t)
def blind_task(task):return {"train":task["train"],"test":[dict(input=p["input"],output=p["input"]) for p in task["test"]]}
def setup_one(root,work,id,task):
    p,r=gen(root,work,id,blind_task(task),"blind")
    return p,r
def score(root,work,id,task,programs):
    if not any(programs.values()):return {"scores":{k:False for k in programs},"generation":None}
    path,g=gen(root,work,id,task,"gold")
    results={}
    for k,p in programs.items():
        results[k]=validate(root,work,path,p,"testing",task["test"]) if p and g["rc"]==0 else {"ok":False}
    return dict(scores={k:v["ok"] for k,v in results.items()},validation=results,generation=g)
def batch(fn,ids,workers,label):
    import psutil
    start=time.monotonic();out={}
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(fn,i):i for i in ids}
        while pending:
            done,_=cf.wait(pending,timeout=5,return_when=cf.FIRST_COMPLETED)
            for f in done:
                i=pending.pop(f)
                try:out[i]=f.result()
                except Exception as e:out[i]={"error":repr(e)}
            n=len(out);t=time.monotonic()-start
            print(f"{label} {n}/{len(ids)} elapsed={t:.2f}s ETA={t*(len(ids)-n)/n if n else None} CPU={psutil.cpu_percent()} RAM={psutil.virtual_memory().percent}",flush=True)
    return out,time.monotonic()-start
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",required=True);ap.add_argument("--work",required=True);ap.add_argument("--out",required=True);ap.add_argument("--workers",type=int,default=4);a=ap.parse_args()
    root=Path(a.root).resolve();work=Path(a.work).resolve();work.mkdir(parents=True,exist_ok=True)
    t=time.monotonic();assert subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()==PIN
    # Teacher is frozen before evaluation; no test-folder solution logs accessed.
    lib=learn(root);print("FROZEN",len(lib["records"]),len(lib["concrete"]),len(lib["templates"]),flush=True)
    tasks={i:json.loads((root/"ARC-PDDL/ARC-master/data/training"/(i+".json")).read_text()) for i in IDS}
    # initialize JIT dependencies through one preflight task, then normal batch
    prep,pwall=batch(lambda i:setup_one(root,work,i,tasks[i]),IDS,a.workers,"blind PDDL")
    valid=[i for i in IDS if not isinstance(prep[i],dict) and prep[i][1]["rc"]==0]
    base,bwall=batch(lambda i:baseline(root,work,prep[i][0],tasks[i]),valid,a.workers,"GPAR baseline")
    # Freeze all baseline choices before opening gold for independent scoring.
    base_choices={i:base.get(i,{}).get("program") for i in IDS}
    bs,swall=batch(lambda i:score(root,work,i,tasks[i],{"base":base_choices[i]}),IDS,a.workers,"baseline verify")
    bcount=sum(x.get("scores",{}).get("base",False) for x in bs.values())
    print("BASELINE",bcount,"/",len(IDS),flush=True)
    report=dict(pin=PIN,ids=IDS,teacher=lib,setup={i:prep[i][1] if i in valid else prep[i] if isinstance(prep[i],dict) else prep[i][1] for i in IDS},baseline=base,baseline_scores=bs,baseline_count=bcount,wall=dict(prep=pwall,base=bwall,verify=swall))
    if bcount>=3 and lib["templates"]:
        # Candidate selection cannot access gold folder; use only blind generated training instances.
        def both(i):
            path=prep[i][0];task=tasks[i]
            c=replay(root,work,path,task,lib["concrete"])
            genlib=candidates(path,task,lib)
            m=replay(root,work,path,task,genlib+lib["concrete"])
            return dict(concrete=c,macro=m,generated=len(genlib))
        rs,rwall=batch(both,valid,a.workers,"transfer")
        def chosen(i,k):return rs.get(i,{}).get(k,{}).get("program") or base_choices[i]
        fs,fwall=batch(lambda i:score(root,work,i,tasks[i],{k:chosen(i,k) for k in ("concrete","macro")}),IDS,a.workers,"transfer verify")
        report.update(transfer=rs,transfer_scores=fs,counts={k:sum(x.get("scores",{}).get(k,False) for x in fs.values()) for k in ("concrete","macro")});report["wall"].update(transfer=rwall,transfer_verify=fwall)
    else:report["transfer_skipped"]="baseline <3/12 or no templates"
    report["total_s"]=time.monotonic()-t
    Path(a.out).write_text(json.dumps(report,indent=2,default=str))
    print("V021_RESULT",json.dumps(dict(baseline=bcount,counts=report.get("counts"),teacher=len(lib["records"]),templates=len(lib["templates"]),total_s=report["total_s"],wall=report["wall"],skip=report.get("transfer_skipped"))),flush=True)
if __name__=="__main__":main()
