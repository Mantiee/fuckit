"""Fuckit v0.4: autonomous artifact-discovery / cultural transmission gate.
Requires fuckit_v04_core.py alongside this file. RTX 3090 CUDA only.
This is a finite-domain program-search experiment, NOT an AGI claim or full ALife simulator.
A genome develops a recurrent controller; its outputs choose bounded search actions.
Tools are executable finite-domain maps; composing tools composes their maps exactly.
No LLM teacher, structural plasticity during life or ecological duel in this gate.
"""
from __future__ import annotations
import argparse, json, os, random, time
from pathlib import Path
import torch
from fuckit_v04_core import develop, OPS

D=256; N=64; M=10; P=16; ARCHIVE=48; K=16
ARMS=('private','success','success_failure','selective','fixed_social','restart','immortal','beam')


def sync(): torch.cuda.synchronize()
def emit(*a): print(*a,flush=True)
def write_json(path,obj):
    p=path.with_suffix('.tmp'); p.write_text(json.dumps(obj,indent=2),encoding='utf-8'); os.replace(p,path)


def primitives(dev):
    x=torch.arange(D,device=dev,dtype=torch.long)
    return torch.stack([x, (x+1)%D, (x+3)%D, (x+17)%D, (x-1)%D,
        x^1,x^7,x^85,x^128, (x*3)%D,(x*5)%D,(x*7)%D,
        ((x<<1)|(x>>7))%D,((x>>1)|(x<<7))%D, x^255, (x+97)%D])


def make_tasks(seed, count, dev, prim, phase):
    """Independent RNG streams. Some tasks extend an earlier unknown function;
    others change regime. The controller never receives targets or task programs."""
    r=random.Random(seed+phase*100003); g=torch.Generator(device=dev).manual_seed(seed+phase*100003)
    x=torch.arange(D,device=dev); tasks=[]; previous=[]
    for t in range(count):
        cue=t%3
        linked=bool(t and t%4!=0)
        if linked:
            j=r.randrange(len(previous)); y=previous[j].clone()
            if t%3==2 and len(previous)>1: y=previous[r.randrange(len(previous))][y]
            for _ in range(1+(t%3==0)): y=prim[r.randrange(1,P)][y]
        else:
            y=x.clone()
            for _ in range(3+(t%3)): y=prim[r.randrange(1,P)][y]
        previous.append(y)
        perm=torch.randperm(D,device=dev,generator=g)
        tasks.append((y,perm[:K],perm[K:],cue,linked))
    return tasks


def score(maps,target,examples):
    """Only public example inputs/outputs influence discovery. Bit agreement
    is a disclosed shaping prior; exact-match count dominates the tie-break."""
    diff=maps[:,examples]^target[examples]
    exact=(diff==0).sum(1)
    bits=sum(((diff>>b)&1).sum(1) for b in range(8))
    return exact*129+(128-bits),exact


def fresh_dna(r):
    n=r.randrange(3,M+1)
    return [['grow',r.choice(OPS),*[r.randrange(5+i) for _ in range(3)]] for i in range(n)]


def mutate(dna,r):
    # Mutations append actual developmental commands. Canonicalize first to
    # keep genome bounded; forward/recurrent edges are reconstructed by wire.
    nodes=[list(n) for n in develop(dna)]; n=len(nodes)
    kind=r.randrange(4)
    if kind==0 and n<M:
        nodes.append([r.choice(OPS),*[r.randrange(5+n) for _ in range(3)]])
    elif kind==1 and n>3:
        nodes.pop(); n-=1
        for row in nodes:
            for j in (1,2,3):
                if row[j]>=4+n: row[j]=r.randrange(4+n)
    elif kind==2: nodes[r.randrange(n)][0]=r.choice(OPS)
    else: nodes[r.randrange(n)][1+r.randrange(3)]=r.randrange(4+n)
    # Grow all nodes first, then wire arbitrary addresses. No illegal genes.
    d=[['grow',row[0],0,0,0] for row in nodes]
    for i,row in enumerate(nodes):
        d.extend(['wire',i,j,row[j+1]] for j in range(3))
    assert tuple(tuple(row) for row in nodes)==develop(d)
    return d


class Controllers:
    def __init__(self,r,dev):
        self.dev=dev; self.r=r; self.dna=[fresh_dna(r) for _ in range(N)]
        self.state=torch.zeros((N,M),device=dev,dtype=torch.long); self.compile()
    def compile(self):
        nodes=[develop(d) for d in self.dna]
        self.mask=torch.tensor([[i<len(n) for i in range(M)] for n in nodes],device=self.dev)
        rows=[list(n)+[('copy',0,0,0)]*(M-len(n)) for n in nodes]
        self.code=torch.tensor([[OPS.index(k[0]) for k in row] for row in rows],device=self.dev)
        self.src=torch.tensor([[k[1:] for k in row] for row in rows],device=self.dev)
    def tick(self,obs):
        v=torch.cat([obs,self.state],1)
        a,b,c=(v.gather(1,self.src[:,:,k]) for k in range(3))
        old=self.state
        candidates=(a,a+b,a-b,a*b,(a==b).long(),(a<b).long(),torch.where(c!=0,a,b),old,torch.maximum(a,b),torch.minimum(a,b))
        nxt=torch.zeros_like(old)
        for k,z in enumerate(candidates): nxt=torch.where(self.code==k,z,nxt)
        self.state=nxt.remainder(D)*self.mask
        return self.state[:,:3]
    def reproduce(self,fitness):
        # Within-population competition for 16 reproduction slots.
        elite=fitness.argsort(descending=True)[:N//4].tolist()
        parent=[self.dna[i] for i in elite]
        self.dna=[parent[i%len(parent)] if i<len(parent) else mutate(self.r.choice(parent),self.r) for i in range(N)]
        self.state.zero_(); self.compile()


class Archive:
    """Bounded individual records: table, example score, public condition,
    author, task index, success indicator. No hidden target in the archive."""
    def __init__(self,dev):
        self.dev=dev; self.maps=torch.empty((0,D),device=dev,dtype=torch.long)
        self.meta=torch.empty((0,5),device=dev,dtype=torch.long)
    def add(self,maps,meta,arm):
        mask=meta[:,4].bool()
        if arm=='success': maps,meta=maps[mask],meta[mask]
        # Limit to recent records. Preserve successes and failures individually.
        self.maps=torch.cat([self.maps,maps],0)[-ARCHIVE:]
        self.meta=torch.cat([self.meta,meta],0)[-ARCHIVE:]
    def pool(self,cue,arm):
        if arm=='selective':
            good=(self.meta[:,1]==cue)
            # Explicitly hand-coded context filter, not evolved.
            return self.maps[good],self.meta[good]
        return self.maps,self.meta


def evaluate(best,target,heldout):
    q=(best[heldout]==target[heldout]).float().mean().item()
    return float(q),bool(q==1.)


def run_evolved(arm,task,prim,ctrl,archive,g,rounds,index,personal,allow_evolution):
    target,examples,heldout,cue,linked=task; dev=prim.device
    old,meta=archive.pool(cue,arm)
    # Immortal individuals retain their own last best map, not other agents' maps.
    if arm=='immortal': old=personal if personal is not None else old
    ident=prim[0].expand(N,D); best=ident.clone(); best_s=torch.full((N,),-1,device=dev,dtype=torch.long)
    last=torch.zeros(N,device=dev,dtype=torch.long)
    # Provenance flag for whether a candidate descends from earlier evidence.
    best_reuse=torch.zeros(N,device=dev,dtype=torch.bool); best_fail=best_reuse.clone()
    records=[]; read_count=torch.zeros((),device=dev,dtype=torch.long); failed_reads=read_count.clone(); offers=read_count.clone()
    rows=torch.arange(N,device=dev)
    for step in range(rounds):
        # Offer one individual record before the decision. Metadata encode its
        # old example-match count, whether its context matches, and its success
        # status. The controller may ignore the offer or try reusing the tool.
        draw=torch.randint(0,1<<24,(N,),device=dev,generator=g)
        k=draw%max(1,len(old))
        code=torch.zeros_like(last)
        if len(old):
            offers+=N
            if arm=='immortal': k=rows; code=torch.full_like(last,68)
            else: code=1+(meta[k,0]//129)*4+(meta[k,1]==cue).long()*2+meta[k,4]
        obs=torch.stack((last.clamp_min(0)%D,best_s.clamp_min(0)%D,torch.full_like(last,cue),code),1)
        decision=ctrl.tick(obs)
        random_action=torch.randint(0,D,(N,3),device=dev,generator=g)
        explore=torch.rand(N,1,device=dev,generator=g)<.35
        decision=torch.where(explore,random_action,decision)
        act=decision[:,0]%6; p=prim[decision[:,1]%P]
        reuse=torch.zeros(N,device=dev,dtype=torch.bool); fail=reuse.clone()
        if old.shape[0]:
            ext=old[k]
            use=(act>=2)&(act<=4); reuse=use | ((act<2)&best_reuse)
            fail=((act<2)&best_fail)
            if arm!='immortal':
                f=~meta[k,4].bool(); fail=fail | (use&f)
                failed_reads+=(use&f).sum()
            read_count+=use.sum()
        else:
            ext=p; act=torch.where((act>=2)&(act<=4),act%2,act)
            reuse=(act<2)&best_reuse; fail=(act<2)&best_fail
        # All candidate actions are chosen by controller outputs, with a
        # disclosed 35% exploration policy. There is no host target solution.
        cand=p.gather(1,best)
        cand=torch.where((act==1)[:,None],best.gather(1,p),cand)
        cand=torch.where((act==2)[:,None],ext.gather(1,best),cand)
        cand=torch.where((act==3)[:,None],best.gather(1,ext),cand)
        cand=torch.where((act==4)[:,None],ext,cand)
        cand=torch.where((act==5)[:,None],p,cand)
        s,ex=score(cand,target,examples); last=ex*15
        better=s>best_s
        best=torch.where(better[:,None],cand,best); best_s=torch.where(better,s,best_s)
        best_reuse=torch.where(better,reuse,best_reuse); best_fail=torch.where(better,fail,best_fail)
        if arm in ('success','success_failure','selective','fixed_social'):
            # Identical record sampling opportunity across cultural arms.
            # At every round randomly sample two actual trials; additionally
            # retain the best trial at end of life below. No gold labels.
            idx=torch.randperm(N,device=dev,generator=g)[:2]
            records.append((cand[idx].clone(),torch.stack([s[idx],torch.full_like(idx,cue),idx,torch.full_like(idx,index),(ex[idx]==K).long()],1)))
    winner=best_s.argmax(); selected=best[winner]; q,solved=evaluate(selected,target,heldout)
    if records:
        idx=best_s.argsort(descending=True)[:4]; ex=best_s[idx]//129
        records.append((best[idx].clone(),torch.stack([best_s[idx],torch.full_like(idx,cue),idx,torch.full_like(idx,index),(ex==K).long()],1)))
        archive.add(torch.cat([x[0] for x in records]),torch.cat([x[1] for x in records]),arm)
    if allow_evolution and arm not in ('immortal','fixed_social','restart'): ctrl.reproduce(best_s)
    elif arm!='immortal': ctrl.state.zero_()
    return dict(accuracy=q,solved=solved,fit=int(best_s[winner].item()//129),linked=linked,candidates=N*rounds,
        archive_offers=int(offers.item()),archive_reads=int(read_count.item()),failure_reads=int(failed_reads.item()),winner_reused=bool(best_reuse[winner].item()),
        winner_failure_ancestry=bool(best_fail[winner].item()),archive_records=len(archive.maps)),best.detach().clone()


def run_beam(task,prim,archive,g,rounds,index):
    """Classical bounded best-first/beam search, with semantic deduplication.
    Same maximum candidate evaluations as each evolutionary population. Uses
    prior trial archive as executable library; no hidden target access."""
    target,examples,heldout,cue,linked=task; dev=prim.device
    budget=N*rounds; old=archive.maps
    pool=torch.cat([prim,old]); pool=torch.unique(pool,dim=0)
    # Count scores for library and primitives against current examples.
    pool=pool[:budget]; s,ex=score(pool,target,examples); spent=len(pool)
    expanded=torch.zeros(len(pool),device=dev,dtype=torch.bool)
    # Repeated expansion of best not-yet-expanded semantic map. Both directions.
    # Library actions are limited to same archive as the evolutionary arm.
    operands=torch.cat([prim,old]); operands=torch.unique(operands,dim=0)
    while spent<budget and bool((~expanded).any().item()):
        priority=s.masked_fill(expanded,-1); p=priority.argmax(); expanded[p]=True
        parent=pool[p].expand(len(operands),D)
        cand=torch.cat([operands.gather(1,parent),parent.gather(1,operands)])
        cand=torch.unique(cand,dim=0)
        # Semantic dedup against previous evaluations, not just genotypes.
        # Chunked to bound temporary memory.
        seen=torch.zeros(len(cand),device=dev,dtype=torch.bool)
        for chunk in pool.split(128):
            seen |= (cand[:,None,:]==chunk[None,:,:]).all(-1).any(-1)
        cand=cand[~seen][:budget-spent]
        if len(cand)==0: continue
        cs,_=score(cand,target,examples); spent+=len(cand)
        pool=torch.cat([pool,cand]); s=torch.cat([s,cs]); expanded=torch.cat([expanded,torch.zeros(len(cand),device=dev,dtype=torch.bool)])
    winner=s.argmax(); q,solved=evaluate(pool[winner],target,heldout)
    # Preserve 4 best and up to 8 actual random records, just as a reusable
    # library. Number of records and actual candidate counts are reported.
    idx=torch.cat([s.argsort(descending=True)[:4],torch.randperm(len(pool),device=dev,generator=g)[:8]])
    ex=s[idx]//129
    archive.add(pool[idx],torch.stack([s[idx],torch.full_like(idx,cue),idx,torch.full_like(idx,index),(ex==K).long()],1),'success_failure')
    return dict(accuracy=q,solved=solved,fit=int(s[winner].item()//129),linked=linked,candidates=spent,
                archive_records=len(archive.maps))


def summarize(rows):
    if not rows: return {}
    def subset(r):
        return dict(n=len(r),solved=sum(x['solved'] for x in r),accuracy=sum(x['accuracy'] for x in r)/max(1,len(r)))
    return dict(all=subset(rows),linked=subset([x for x in rows if x['linked']]),unlinked=subset([x for x in rows if not x['linked']]),
        candidates=sum(x['candidates'] for x in rows),seconds=sum(x['seconds'] for x in rows),
        archive_offers=sum(x.get('archive_offers',0) for x in rows),archive_reads=sum(x.get('archive_reads',0) for x in rows),failure_reads=sum(x.get('failure_reads',0) for x in rows),
        reused_winners=sum(x.get('winner_reused',False) for x in rows),failure_ancestry_winners=sum(x.get('winner_failure_ancestry',False) for x in rows))


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seeds',type=int,default=3); ap.add_argument('--dev-tasks',type=int,default=12); ap.add_argument('--test-tasks',type=int,default=8); ap.add_argument('--rounds',type=int,default=16); ap.add_argument('--minutes',type=float,default=15); args=ap.parse_args()
    if not (1<=args.seeds<=10 and 1<=args.dev_tasks<=64 and 1<=args.test_tasks<=64 and 1<=args.rounds<=64 and 0<args.minutes<=30): ap.error('invalid bounded budget')
    if not torch.cuda.is_available(): raise SystemExit('CUDA required; no CPU fallback')
    dev=torch.device('cuda:0'); name=torch.cuda.get_device_name(dev)
    if 'RTX 3090' not in name: raise SystemExit('Expected RTX 3090, got '+name)
    emit(name,torch.__version__,torch.version.cuda)
    emit('CULTURAL ARTIFACT GATE; finite maps, hidden targets; no teacher, no ecological duels or lifetime structural growth.')
    out=Path(__file__).resolve().parent/'fuckit_v04_runs'/time.strftime('%Y%m%d_%H%M%S_experiment'); out.mkdir(parents=True,exist_ok=False)
    report=dict(config=vars(args),device=name,status='RUNNING',results={},limitations=['finite lookup-table domain','hand-coded candidate actions, score shaping, and selective evidence filter','genome evolves search controller, not learning primitive or within-life topology','immortal controls retain personal best map and recurrent state, not all prior trials','restart control resets state but keeps initial genome; fixed_social uses culture without genome selection','failure records are offered as contextual metadata and reusable artifacts, not automatic causal conclusions','archive sizes and read opportunities differ across arms; report actual counts','beam is a finite-domain baseline, not Stitch/DreamCoder','no teacher, no ecological direct competition','test sequence permits online discovery but no genome selection','time limit checked between tasks; final snapshots are not exact-resume checkpoints'])
    start=time.perf_counter(); deadline=start+60*args.minutes; prim=primitives(dev)
    for seed in range(args.seeds):
        tasks={'dev':make_tasks(1000+seed,args.dev_tasks,dev,prim,0),'test':make_tasks(4000+seed,args.test_tasks,dev,prim,1)}
        report['results'][str(seed)]={}
        for arm in ARMS:
            r=random.Random(seed+8000); g=torch.Generator(device=dev).manual_seed(seed+9000)
            ctrl=Controllers(r,dev) if arm!='beam' else None; archive=Archive(dev); personal=None
            arm_data={'dev':[],'test':[]}; report['results'][str(seed)][arm]=arm_data
            emit(f'Seed {seed} {arm}')
            for phase in ('dev','test'):
                for j,task in enumerate(tasks[phase]):
                    if time.perf_counter()>=deadline:
                        report['status']='TIME_LIMIT'; report['seconds']=time.perf_counter()-start; write_json(out/'report.json',report); emit('TIME_LIMIT',out/'report.json'); return
                    sync(); t=time.perf_counter(); torch.cuda.reset_peak_memory_stats(dev)
                    idx=j+(args.dev_tasks if phase=='test' else 0)
                    if arm=='beam': result=run_beam(task,prim,archive,g,args.rounds,idx)
                    else: result,personal=run_evolved(arm,task,prim,ctrl,archive,g,args.rounds,idx,personal,phase=='dev')
                    sync(); result['seconds']=time.perf_counter()-t; result['peak_allocated_bytes']=torch.cuda.max_memory_allocated(dev)
                    arm_data[phase].append(result)
                    emit(f'  {phase} {j+1}/{len(tasks[phase])}: fit={result["fit"]}/{K} heldout={result["accuracy"]:.3f} trials={result["candidates"]} {result["seconds"]:.3f}s')
                arm_data[phase+'_summary']=summarize(arm_data[phase]); write_json(out/'report.json',report)
            # Scientific result plus inspectable final genomes/archive. Not a resume checkpoint.
            path=out/f'seed{seed}_{arm}.pt'; tmp=path.with_suffix('.tmp')
            torch.save(dict(dna=ctrl.dna if ctrl else None,state=ctrl.state if ctrl else None,archive_maps=archive.maps,archive_meta=archive.meta,personal=personal),tmp); os.replace(tmp,path)
            emit('  TEST',json.dumps(arm_data['test_summary'],separators=(',',':')))
    report['status']='COMPLETE_NO_AUTOMATIC_GO'; report['seconds']=time.perf_counter()-start; write_json(out/'report.json',report)
    emit('\nHeld-out summary (all seeds):')
    for arm in ARMS:
        rows=[x for seed in report['results'].values() for x in seed[arm]['test']]
        v=summarize(rows); emit(f'  {arm:17s} solved={v["all"]["solved"]}/{v["all"]["n"]} acc={v["all"]["accuracy"]:.4f} candidates={v["candidates"]} seconds={v["seconds"]:.3f} reused={v["reused_winners"]} failure_ancestry={v["failure_ancestry_winners"]}')
    emit(f'{report["status"]}; {report["seconds"]:.2f}s\nReport: {out / "report.json"}')

if __name__=='__main__':
    with torch.inference_mode(): main()
