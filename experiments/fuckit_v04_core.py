"""Fuckit v0.4 core qualification. Windows / RTX 3090 / PyTorch CUDA.
No training, teacher, autonomous search or scientific efficacy claim in this gate.
Run: python fuckit_v04_core.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
import torch

VERSION = "0.4-core-1"
INPUTS, MAX_NODES, MAX_GENES, MAX_TOOL_OPS = 4, 32, 96, 64
MAX_ARTIFACTS, MAX_RECORDS = 256, 4096
OPS = ("copy", "add", "sub", "mul", "eq", "lt", "select", "hold", "max", "min")
TOOL_OPS = ("add", "sub", "mul", "xor")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def develop(dna):
    """Host-only bounded developmental interpreter. Node addresses 0..3 are inputs.
    GROW adds a node; WIRE rewrites its sources; TYPE changes its primitive.
    References may be recurrent, but must exist when the gene executes.
    Genes are instructions, not a feature mask or a saved network.
    """
    require(isinstance(dna, (list, tuple)) and 0 < len(dna) <= MAX_GENES, "DNA length")
    nodes = []
    for gene in dna:
        require(isinstance(gene, (list, tuple)) and len(gene) > 0, "bad gene")
        kind = gene[0]
        if kind == "grow":
            require(len(gene) == 5 and len(nodes) < MAX_NODES, "grow bounds")
            _, op, a, b, c = gene
            require(op in OPS, "unknown primitive")
            require(all(type(i) is int and 0 <= i < INPUTS + len(nodes) + 1 for i in (a,b,c)), "bad address")
            nodes.append([op,a,b,c])
        elif kind == "wire":
            require(len(gene) == 4, "bad wire")
            _, n, slot, src = gene
            require(type(n) is int and 0 <= n < len(nodes) and type(slot) is int and 0 <= slot < 3, "bad wire index")
            require(type(src) is int and 0 <= src < INPUTS + len(nodes), "bad wire source")
            nodes[n][slot + 1] = src
        elif kind == "type":
            require(len(gene) == 3, "bad type")
            _, n, op = gene
            require(type(n) is int and 0 <= n < len(nodes) and op in OPS, "bad type instruction")
            nodes[n][0] = op
        else:
            raise ValueError("unknown developmental instruction")
    require(bool(nodes), "empty brain")
    return tuple(tuple(n) for n in nodes)


class Brain:
    """Bounded synchronous recurrent register graph; no growing token history.
    Batched independent agents with the same genotype. Integer values modulo 256.
    Runtime feedback is an input. No built-in SGD/Hebbian update rule.
    """
    def __init__(self, dna, batch, device):
        self.dna = [list(g) for g in dna]
        self.nodes = develop(self.dna)
        self.device = torch.device(device)
        self.state = torch.zeros((batch, len(self.nodes)), dtype=torch.int64, device=self.device)
        self.codes = torch.tensor([OPS.index(n[0]) for n in self.nodes], device=self.device)
        self.sources = torch.tensor([n[1:] for n in self.nodes], device=self.device)
        self.steps = 0
        self.nominal_updates = 0

    def tick(self, inputs):
        require(inputs.device == self.state.device and inputs.dtype == torch.int64, "input device/dtype")
        require(tuple(inputs.shape) == (self.state.shape[0], INPUTS), "input shape")
        values = torch.cat((inputs.remainder(256), self.state), dim=1)
        a, b, c = (values[:, self.sources[:, k]] for k in range(3))
        candidates = (a, a+b, a-b, a*b, (a==b).long(), (a<b).long(),
                      torch.where(c != 0, a, b), self.state, torch.maximum(a,b), torch.minimum(a,b))
        result = torch.zeros_like(self.state)
        for k, v in enumerate(candidates):
            result = torch.where(self.codes == k, v, result)
        self.state = result.remainder(256)
        self.steps += 1
        self.nominal_updates += self.state.numel()  # logical node updates, NOT FLOPs
        return self.state.clone()

    def checkpoint(self):
        return dict(dna=self.dna, state=self.state.clone(), steps=self.steps, nominal_updates=self.nominal_updates)

    @classmethod
    def restore(cls, saved, device):
        brain = cls(saved['dna'], saved['state'].shape[0], device)
        require(tuple(saved['state'].shape) == tuple(brain.state.shape), "checkpoint state shape")
        brain.state.copy_(saved['state'].to(device))
        brain.steps = int(saved['steps'])
        brain.nominal_updates = int(saved['nominal_updates'])
        return brain


@dataclass(frozen=True)
class Artifact:
    id: str
    author: int
    parents: tuple
    ops: tuple


class Culture:
    """Host metadata only. Executable tool evaluation and agent computation on CUDA.
    Immutable tools and individual observations; no averaging or free memory inheritance.
    Records are evidence, not universal facts. This gate uses scripted agents.
    """
    def __init__(self):
        self.tools = {}
        self.records = []

    def build(self, author, parts):
        require(type(author) is int and isinstance(parts, (tuple,list)) and 0 < len(parts) <= MAX_TOOL_OPS, "bad tool")
        ops, parents = [], []
        for part in parts:
            if isinstance(part, str):
                require(part in self.tools, "unknown artifact")
                ops.extend(self.tools[part].ops)
                parents.append(part)
            else:
                require(isinstance(part, (tuple,list)) and len(part)==2, "bad opcode")
                op, value = part
                require(op in TOOL_OPS and type(value) is int and 0 <= value < 256, "bad tool operand")
                ops.append((op,value))
            require(len(ops) <= MAX_TOOL_OPS, "tool too long")
        key = digest(dict(author=author, parents=parents, ops=ops))
        if key not in self.tools:
            require(len(self.tools) < MAX_ARTIFACTS, "artifact budget exhausted")
            self.tools[key] = Artifact(key, author, tuple(parents), tuple(ops))
        return key

    def run(self, key, x):
        require(x.device.type == 'cuda' and x.dtype == torch.int64, "CUDA tool inputs required")
        y = x.remainder(256)
        for op, value in self.tools[key].ops:
            if op == 'add': y = y + value
            elif op == 'sub': y = y - value
            elif op == 'mul': y = y * value
            elif op == 'xor': y = y ^ value
            else: raise ValueError('invalid stored opcode')
            y = y.remainder(256)
        return y

    def record(self, actor, key, condition, correct, total):
        require(key in self.tools and type(actor) is int and isinstance(condition,str), "bad evidence")
        require(0 <= correct <= total and total > 0 and len(self.records) < MAX_RECORDS, "evidence bounds")
        self.records.append(dict(actor=actor, artifact=key, condition=condition, correct=correct, total=total,
                                 source='environment', ordinal=len(self.records)))

    def snapshot(self):
        return {'tools': [dict(id=a.id, author=a.author, parents=list(a.parents), ops=[list(x) for x in a.ops]) for a in self.tools.values()],
                'records': [dict(r) for r in self.records]}

    @classmethod
    def restore(cls, saved):
        c = cls()
        for a in saved['tools']:
            ops = tuple(tuple(o) for o in a['ops'])
            require(len(c.tools) < MAX_ARTIFACTS and 0 < len(ops) <= MAX_TOOL_OPS, 'invalid checkpoint tool size')
            require(all(p in c.tools for p in a['parents']), 'invalid dependencies')
            require(all(o in TOOL_OPS and type(v) is int and 0 <= v < 256 for o,v in ops), 'invalid checkpoint opcode')
            require(a['id'] == digest(dict(author=a['author'],parents=a['parents'],ops=ops)), 'tool checksum mismatch')
            c.tools[a['id']] = Artifact(a['id'],a['author'],tuple(a['parents']),ops)
        for r in saved['records']:
            require(r['ordinal']==len(c.records) and r['source']=='environment', 'invalid record provenance')
            c.record(r['actor'],r['artifact'],r['condition'],r['correct'],r['total'])
        return c


def atomic_save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temp)
    os.replace(temp,path)


def qualification(out, device, results):
    def check(name, condition):
        if not bool(condition): raise AssertionError(name)
        results[name] = True
        print('PASS', name, flush=True)

    # Fixed, known fixtures. NOT evolved agents. Node 0 adds external input to its old state.
    dna = [['grow','add',0,4,0]]
    # Child DNA changes actual topology (new recurrent node) and first node operation.
    child_dna = dna + [['grow','copy',4,0,0],['type',0,'sub'],['wire',0,0,4],['wire',0,1,0]]
    parent = Brain(dna, 64, device)
    child = Brain(child_dna, 64, device)
    check('development changes topology and operation', len(child.nodes)==2 and parent.nodes[0][0]=='add' and child.nodes[0][0]=='sub')
    check('genotype and developed brain separate', parent.dna == dna and child.dna != parent.dna)
    x = torch.zeros((64,INPUTS),dtype=torch.int64,device=device)
    x[:,0]=3
    check('recurrent memory first tick', torch.all(parent.tick(x)==3).item())
    check('recurrent memory second tick', torch.all(parent.tick(x)==6).item())
    check('newborn has no parental state', torch.count_nonzero(child.state).item()==0)
    check('mutated phenotype changes execution', torch.all(child.tick(x)[:,0]==253).item())
    try:
        develop([['grow','add',999,0,0]])
    except ValueError:
        check('invalid DNA rejected', True)
    else:
        raise AssertionError('unsafe DNA accepted')

    # Exercise every primitive independently with fixed operands and a second tick.
    for op, expected in zip(OPS,(7,10,4,21,0,0,7,0,7,3)):
        b = Brain([['grow',op,0,1,2]],1,device)
        inp = torch.tensor([[7,3,1,0]],device=device,dtype=torch.int64)
        check('opcode '+op, b.tick(inp).item()==expected)

    c = Culture()
    tool = c.build(100,[('add',3)])
    composite = c.build(101,[tool,('mul',2)])
    check('tool reuse by another author with dependency', c.tools[composite].parents==(tool,) and c.tools[tool].author!=c.tools[composite].author)
    # Independent expected values for scripted fixture; no autonomous agent policy yet.
    grid = torch.arange(256,device=device,dtype=torch.int64)
    target_a = ((grid+3)*2).remainder(256)
    target_b = (grid+3).remainder(256)
    got = c.run(composite,grid)
    check('composed tool functional on complete domain A', torch.equal(got,target_a))
    correct_b = int((got==target_b).sum().item())
    c.record(101,composite,'A',256,256)
    c.record(101,composite,'B',correct_b,256)
    check('prior success can become failure', correct_b < 256)
    check('failure retains context and provenance', c.records[-1]['condition']=='B' and c.records[-1]['actor']==101)
    check('success and failure separate', len(c.records)==2 and c.records[0]['correct']==256)
    try:
        c.build(101,[('exec',1)])
    except ValueError:
        check('unknown tool opcode rejected',True)
    else:
        raise AssertionError('unsafe tool accepted')
    try:
        c.build(101,[composite]*33)
    except ValueError:
        check('tool composition bounded',True)
    else:
        raise AssertionError('unbounded tool accepted')

    # Simulate newborn with same DNA and access to persisted public artifacts only.
    newborn = Brain(dna,64,device)
    check('personal state reset at birth', torch.count_nonzero(newborn.state).item()==0)
    check('public artifact remains usable after simulated birth', torch.equal(c.run(composite,grid),target_a))

    # Atomic checkpoint and deterministic next-step replay, including CUDA RNG.
    state_path = out/'checkpoint.pt'
    torch.cuda.manual_seed(20261216)
    atomic_save(state_path,dict(version=VERSION, brain=parent.checkpoint(), culture=c.snapshot(),
                               cuda_rng=torch.cuda.get_rng_state(device), cpu_rng=torch.random.get_rng_state()))
    next_in = torch.randint(0,256,x.shape,device=device)
    expected = parent.tick(next_in)
    saved = torch.load(state_path,map_location='cpu',weights_only=True)
    require(saved['version']==VERSION,'checkpoint version')
    restored=Brain.restore(saved['brain'],device)
    culture_restored=Culture.restore(saved['culture'])
    torch.cuda.set_rng_state(saved['cuda_rng'],device)
    torch.random.set_rng_state(saved['cpu_rng'])
    replay_in=torch.randint(0,256,x.shape,device=device)
    check('CUDA RNG restored',torch.equal(next_in,replay_in))
    check('checkpoint replay exact',torch.equal(expected,restored.tick(replay_in)))
    check('checkpoint culture exact',culture_restored.snapshot()==c.snapshot())
    check('checkpoint counters exact',restored.nominal_updates==parent.nominal_updates and restored.steps==parent.steps)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'fuckit_v04_runs')
    args=parser.parse_args()
    require(torch.cuda.is_available(),'CUDA unavailable; no CPU fallback')
    ids=[i for i in range(torch.cuda.device_count()) if 'RTX 3090' in torch.cuda.get_device_name(i).upper()]
    require(bool(ids),'RTX 3090 not found; no fallback to another GPU')
    device=torch.device('cuda',ids[0]); torch.cuda.set_device(device)
    print(f'{torch.cuda.get_device_name(device)}; torch {torch.__version__}; CUDA {torch.version.cuda}',flush=True)
    print('ENGINE QUALIFICATION ONLY. No autonomous evolution, teacher or efficacy benchmark.',flush=True)
    out=args.out/time.strftime('%Y%m%d_%H%M%S'); out.mkdir(parents=True,exist_ok=False)
    torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
    start=time.perf_counter()
    results={}; error=None
    try:
        with torch.inference_mode(): qualification(out,device,results)
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
        print('FAIL',error,flush=True)
        raise
    finally:
        torch.cuda.synchronize(device)
        elapsed=time.perf_counter()-start
        report=dict(version=VERSION,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    gpu=torch.cuda.get_device_name(device),torch_version=str(torch.__version__),cuda=torch.version.cuda,
                    checks=results,status='PASS_CORE_ONLY' if error is None else 'FAIL_CORE',error=error,
                    synchronized_wall_seconds=elapsed,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    limitations=['scripted fixtures, not autonomous discoveries','no evolution or selection loop','no LLM teacher','no actual learning-rule evolution','no competition','no full ecological checkpoint','no evidence of scientific efficacy'])
        (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(report['status'],f'{elapsed:.3f}s',flush=True)
        print('Report:',out/'report.json',flush=True)


if __name__=='__main__':
    main()
