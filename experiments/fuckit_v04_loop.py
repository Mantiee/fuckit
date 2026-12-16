"""Fuckit v0.4 closed-loop integration gate, not an intelligence benchmark.
Put next to fuckit_v04_core.py. Windows CMD: python fuckit_v04_loop.py
All brain ticks and task execution use the RTX 3090. Host orchestrates bounded actions.
"""
from __future__ import annotations
import json, time
from pathlib import Path
import torch
from fuckit_v04_core import Brain, Culture, TOOL_OPS, MAX_TOOL_OPS, MAX_RECORDS, MAX_ARTIFACTS

# Public action ABI. Each action comes exclusively from three brain registers.
# 0 example, 1 append primitive, 2 test/publish, 3 clear, 4 read evidence,
# 5 import artifact, 6 idle. No access to evaluator, files or another brain.
# Event codes 99/100 make the hand-written integration fixture particularly simple.
# These are protocol constants, NOT a learned strategy.
INITIAL, APPENDED, TESTED, CLEARED, EXAMPLE, RECORD, IMPORTED, IDLE, REJECTED = 99,100,103,104,105,106,107,108,109
N_EXAMPLES = 4

class Task:
    def __init__(self, device, context, factor):
        self.device = device
        self.context = context
        self.examples = torch.tensor([0,5,17,93], device=device,dtype=torch.int64)
        self.validation = torch.arange(256,device=device,dtype=torch.int64)
        self._factor = factor # private evaluator only, never passed to brain
    def target(self,x): return ((x+3)*self._factor).remainder(256)
    def example(self,index):
        x = self.examples[index:index+1]
        return int(x.item()), int(self.target(x).item())
    def evaluate(self,culture,key):
        return int((culture.run(key,self.examples)==self.target(self.examples)).sum().item())
    def heldout(self,culture,key):
        return int((culture.run(key,self.validation)==self.target(self.validation)).sum().item())

class Agent:
    def __init__(self, actor, dna, task, culture, budget=24):
        self.actor,self.task,self.culture = actor,task,culture
        self.brain = Brain(dna,1,task.device)
        assert len(self.brain.nodes)>=3
        self.budget = budget
        self.draft = []
        self.events = []
        self.obs = (INITIAL,0,0,0)
        self.last_artifact = None
        self.steps=0
    def length(self):
        return sum(len(self.culture.tools[p].ops) if isinstance(p,str) else 1 for p in self.draft)
    def dispatch(self,action,a,b):
        c,t=self.culture,self.task
        if action==0:
            index=a%N_EXAMPLES
            x,y=t.example(index)
            return EXAMPLE,index,x,y
        if action==1:
            if self.length()>=MAX_TOOL_OPS: return REJECTED,action,0,0
            self.draft.append((TOOL_OPS[a%len(TOOL_OPS)],b%256))
            return APPENDED,self.length(),0,0
        if action==2:
            if not self.draft or len(c.records)>=MAX_RECORDS or len(c.tools)>=MAX_ARTIFACTS:
                return REJECTED,action,0,0
            key=c.build(self.actor,self.draft)
            correct=t.evaluate(c,key)
            c.record(self.actor,key,str(t.context),correct,N_EXAMPLES)
            self.last_artifact=key
            return TESTED,correct,N_EXAMPLES,0
        if action==3:
            self.draft.clear(); return CLEARED,0,0,0
        if action==4:
            if a>=len(c.records): return REJECTED,action,0,0
            r=c.records[a]; key=r['artifact']; idx=list(c.tools).index(key)
            # Record condition IDs are public identifiers, not hidden target parameters.
            return RECORD,idx,int(r['condition']),r['correct']
        if action==5:
            if a>=len(c.tools): return REJECTED,action,0,0
            key=list(c.tools)[a]
            if self.length()+len(c.tools[key].ops)>MAX_TOOL_OPS: return REJECTED,action,0,0
            self.draft.append(key)
            return IMPORTED,self.length(),0,0
        return IDLE,0,0,0
    def step(self):
        if self.steps>=self.budget: raise RuntimeError('action budget exhausted')
        before=self.obs
        x=torch.tensor([before],device=self.task.device,dtype=torch.int64)
        result=self.brain.tick(x)[0,:3].tolist()
        action,a,b=result[0]%7,result[1],result[2]
        self.obs=self.dispatch(action,a,b)
        self.steps+=1
        self.events.append(dict(before=list(before),action=action,a=a,b=b,after=list(self.obs)))
        return self.obs

# All brains below are manually constructed positive/negative controls. They are
# not candidate learned policies. No environment action is hardcoded in step().
def copy_dna(a,b,c):
    return [['grow','copy',a,0,0],['grow','copy',b,0,0],['grow','copy',c,0,0]]

def main():
    if not torch.cuda.is_available(): raise SystemExit('CUDA required; no CPU fallback')
    dev=torch.device('cuda:0'); name=torch.cuda.get_device_name(dev)
    if 'RTX 3090' not in name: raise SystemExit(f'Expected RTX 3090, got {name}')
    print(name,torch.__version__,torch.version.cuda,flush=True)
    print('CLOSED-LOOP INTEGRATION ONLY. Handwritten positive controls; no evolution, teacher or efficacy claim.',flush=True)
    torch.cuda.synchronize(); start=time.perf_counter(); checks={}; traces={}
    def check(n,v):
        if not v: raise AssertionError(n)
        checks[n]=True; print('PASS',n,flush=True)
    c=Culture(); t=Task(dev,17,1)
    # The fixture protocol: initialize from one visible example, then let its DNA
    # select the append and test actions using observed event codes. The host
    # supplies the initial example only, not subsequent actions.
    parent=Agent(10,copy_dna(0,1,2),t,c)
    x,y=t.example(0); parent.obs=(INITIAL,x,y,0)
    check('brain selects append from observation',parent.step()[0]==APPENDED and parent.draft==[('add',3)])
    check('brain selects test after append feedback',parent.step()==(TESTED,4,4,0))
    key=parent.last_artifact
    check('independent full-domain verifier',t.heldout(c,key)==256)
    check('public record generated from actual result',c.records[0]['correct']==4 and c.records[0]['actor']==10)
    traces['parent']=parent.events
    # Same genome, altered initial observation: different generated candidate.
    wrong=Agent(11,copy_dna(0,1,2),t,c)
    wrong.obs=(INITIAL,0,2,0); wrong.step(); wrong.step()
    check('same DNA different observation different action argument',wrong.draft==[('add',2)] and c.records[-1]['correct']==0)
    check('failures are individual records',len(c.records)==2 and c.records[0]['correct']==4 and c.records[1]['correct']==0)
    traces['wrong']=wrong.events
    # Read a real failure via brain output. This is a fixed interface fixture,
    # not a claim that the brain has inferred a rule from that failure.
    observer=Agent(12,copy_dna(0,1,2),t,c)
    observer.obs=(4,1,0,0)
    check('brain can request individual failure',observer.step()==(RECORD,1,17,0))
    check('private state and draft not inherited',observer.brain.steps==1 and not observer.draft)
    traces['observer']=observer.events
    # Newborn can import parent artifact by an explicit action, with no inherited
    # private state. Change task to illustrate that prior success is contextual.
    changed=Task(dev,23,2)
    child=Agent(13,copy_dna(0,1,2),changed,c)
    check('child born with zero state',int(torch.count_nonzero(child.brain.state).item())==0 and not child.draft)
    child.obs=(5,0,0,0)
    check('brain explicitly imports public artifact',child.step()[0]==IMPORTED and child.draft==[key])
    child.obs=(2,0,0,0) # separate fixture stimulus, not an autonomous decision sequence
    child.step()
    check('prior success fails in different context',c.records[-1]['condition']=='23' and c.records[-1]['correct']<4)
    child.obs=(1,TOOL_OPS.index('mul'),2,0); child.step()
    child.obs=(2,0,0,0); child.step()
    check('successor tool reuses prior tool',key in c.tools[child.last_artifact].parents)
    check('successor improves under changed condition',changed.heldout(c,child.last_artifact)==256 and changed.heldout(c,key)<256)
    traces['child_fixture']=child.events
    # Mutation changes action under identical input. No fallback from host.
    mutated=copy_dna(0,1,2)+[['type',0,'sub']]
    m=Agent(14,mutated,t,c); m.obs=(INITIAL,0,3,0); m.step()
    check('mutation changes actual action',m.events[0]['action']!=parent.events[0]['action'] and not m.draft)
    traces['mutant']=m.events
    bounded=Agent(15,copy_dna(0,1,2),t,c,budget=1); bounded.obs=(5,255,0,0)
    check('invalid artifact handle rejected',bounded.step()[0]==REJECTED)
    try: bounded.step()
    except RuntimeError: check('action budget enforced',True)
    else: raise AssertionError('budget')
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    out=Path(__file__).resolve().parent/'fuckit_v04_runs'/time.strftime('%Y%m%d_%H%M%S_loop')
    out.mkdir(parents=True,exist_ok=False)
    report=dict(status='PASS_LOOP_ONLY',checks=checks,traces=traces,culture=c.snapshot(),seconds=elapsed,device=name,
                limitations=['handwritten controllers','some fixture observations supplied explicitly','no autonomous discovery or evolution','no demonstrated observational learning','no competition or teacher','toy arithmetic domain'])
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'PASS_LOOP_ONLY {len(checks)}/{len(checks)} {elapsed:.3f}s\nReport: {out / "report.json"}',flush=True)

if __name__=='__main__':
    with torch.inference_mode(): main()
