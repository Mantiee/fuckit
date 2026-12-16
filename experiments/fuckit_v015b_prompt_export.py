"""Read BNqMark's four-decimal ASCII CPT prompts as data, never execute pickle/code.
Official ground truths refer to original CPTs, not necessarily rounded prompts.
"""
import argparse, hashlib, itertools, json, math, re, time
from pathlib import Path

REV='aa3e8d5920e6d702013026f99056e03ffff04cf7'
DATASET='ferjorosa/bnqmark-20'
MARK='**Conditional Probability Tables (CPTs):**'
ATOM=re.compile(r'([A-Za-z0-9_]+)\(([A-Za-z0-9_]+)\)')
NUM=re.compile(r'(?:0|1)\.\d{4}')

def atom(s):
    m=ATOM.fullmatch(s)
    if not m: raise ValueError(f'bad variable/state {s[:80]}')
    return m.groups()

def number(s):
    if not NUM.fullmatch(s) or not 0<=float(s)<=1: raise ValueError('bad probability literal')
    return float(s)

def parts(prompt):
    if not isinstance(prompt,str) or len(prompt)>10_000_000 or prompt.count(MARK)!=1: raise ValueError('missing or ambiguous CPT section')
    after=prompt.replace('\r\n','\n').split(MARK,1)[1]
    if '\n## Query\n' not in after: raise ValueError('missing query section')
    block,query=after.split('\n## Query\n',1)
    return block.strip(),query.strip().splitlines()[0].strip()

def parse_cpts(block,name):
    domains={}; factors=[]; max_dev=0.
    def domain(v,values):
        s=sorted(set(values))
        if len(s)!=2 or (v in domains and domains[v]!=s): raise ValueError(f'inconsistent binary states {v}')
        domains[v]=s
    for table in re.split(r'\n\s*\n',block):
        rows=[]
        for line in table.splitlines():
            line=line.strip()
            if re.fullmatch(r'\+(?:-+\+)+',line): continue
            if not (line.startswith('|') and line.endswith('|')): raise ValueError('unexpected text in CPT table')
            rows.append([c.strip() for c in line[1:-1].split('|')])
        if not rows or len(set(map(len,rows)))!=1: raise ValueError('ragged table')
        if rows[0]==['Node(Value)','Probability']:
            childrows=rows[1:]; pairs=[atom(r[0]) for r in childrows]
            if len(set(v for v,s in pairs))!=1: raise ValueError('multiple root variables')
            v=pairs[0][0]; domain(v,[s for _,s in pairs]); d={s:number(r[1]) for (_,s),r in zip(pairs,childrows)}
            if len(childrows)!=2 or len(d)!=2: raise ValueError('duplicate root row')
            parents=[]; a=[d[s] for s in domains[v]]
        else:
            parentrows=[]; j=0
            while j<len(rows) and re.fullmatch(r'[A-Za-z0-9_]+',rows[j][0]): parentrows.append(rows[j]); j+=1
            parents=[r[0] for r in parentrows]; childrows=rows[j:]; pairs=[atom(r[0]) for r in childrows]
            if not parents or len(set(parents))!=len(parents) or len(pairs)!=2 or len(set(v for v,s in pairs))!=1: raise ValueError('invalid conditional layout')
            v=pairs[0][0]; domain(v,[s for _,s in pairs]); bystate={s:r[1:] for (_,s),r in zip(pairs,childrows)}
            if v in parents or len(bystate)!=2: raise ValueError('duplicate child')
            cols=[]
            for p,r in zip(parents,parentrows):
                labels=[atom(c) for c in r[1:]]
                if any(x!=p for x,s in labels): raise ValueError('wrong parent header')
                values=[s for x,s in labels]; domain(p,values); cols.append(values)
            observed=list(zip(*cols)); expected=list(itertools.product(*(domains[p] for p in parents)))
            if len(observed)!=len(expected) or set(observed)!=set(expected): raise ValueError('missing/duplicate parent assignment')
            index={x:i for i,x in enumerate(observed)}; a=[number(bystate[s][index[c]]) for c in expected for s in domains[v]]
        for i in range(0,len(a),2):
            z=sum(a[i:i+2]); max_dev=max(max_dev,abs(z-1))
            if z<=0 or abs(z-1)>0.00010000001: raise ValueError('invalid rounded CPT normalization')
            a[i:i+2]=[x/z for x in a[i:i+2]]
        factors.append({'v':parents+[v],'child':v,'a':a})
    children=[f['child'] for f in factors]
    if len(children)!=len(set(children)) or set(children)!=set(domains): raise ValueError('incomplete/duplicate network')
    done=set()
    while len(done)<len(domains):
        nxt=done|{f['child'] for f in factors if set(f['v'][:-1])<=done}
        if nxt==done: raise ValueError('cyclic graph')
        done=nxt
    return {'name':name,'states':domains,'factors':sorted(factors,key=lambda f:f['child']),'rounding_max_row_deviation':max_dev}

def parse_query(row,net,rendered):
    def field(key):
        x=row[key]; return json.loads(x) if isinstance(x,str) else x
    t,e=field('target'),field('evidence')
    if not rendered.startswith('P(') or not rendered.endswith(')'): raise ValueError('invalid query syntax')
    def assignments(text):
        out={}
        for item in text.split(',') if text.strip() else []:
            m=re.fullmatch(r'\s*([A-Za-z0-9_]+)\s*=\s*([A-Za-z0-9_]+)\s*',item)
            if not m or m[1] in out: raise ValueError('invalid query assignment')
            out[m[1]]=m[2]
        return out
    items=rendered[2:-1].split('|')
    if len(items)>2 or assignments(items[0])!=t or (assignments(items[1]) if len(items)==2 else {})!=e or not t or set(t)&set(e): raise ValueError('query metadata/prompt mismatch')
    p=float(row['probability'])
    if not math.isfinite(p) or not 0<=p<=1: raise ValueError('bad reference probability')
    return {'id':row['query_uuid'],'target':{v:net['states'][v].index(s) for v,s in t.items()},'evidence':{v:net['states'][v].index(s) for v,s in e.items()},'reference':p}

def export(queries,prompts,expected=(78,434)):
    byid={r['query_uuid']:r for r in queries}; nets={}; query_map={}; seen={}; hashes={}; count=0
    if len(byid)!=len(queries) or len(byid)!=expected[1]: raise ValueError('query count/duplicates')
    for r in prompts:
        qid=r['query_uuid']; meta=byid[qid]; name=meta['bn_uuid']; block,rendered=parts(r['full_prompt']); digest=hashlib.sha256(block.encode()).hexdigest()
        if name not in nets or digest not in hashes[name]:
            n=parse_cpts(block,name)
            if name in nets and n!=nets[name]: raise ValueError('conflicting CPTs across prompts')
            nets[name]=n; hashes.setdefault(name,set()).add(digest)
        q=parse_query(meta,nets[name],rendered)
        if qid in seen and q!=seen[qid]: raise ValueError('conflicting repeated query')
        if qid not in seen: seen[qid]=q; query_map.setdefault(name,[]).append(q)
        count+=1
    if len(nets)!=expected[0] or len(seen)!=expected[1]: raise ValueError(f'incomplete export: {len(nets)} networks, {len(seen)} queries')
    return {'networks':list(nets.values()),'queries':query_map,'provenance':{'dataset':DATASET,'revision':REV,'mode':'rounded ASCII prompt CPTs; no pickle/code execution','prompt_rows':count}}

def self_test():
    root=lambda v,a,b:f'+---+---+\n| Node(Value) | Probability |\n+---+---+\n| {v}(s0) | {a} |\n+---+---+\n| {v}(s1) | {b} |\n+---+---+'
    child='+---+---+---+\n| A | A(s1) | A(s0) |\n+---+---+---+\n| B(s1) | 0.1000 | 0.8000 |\n+---+---+---+\n| B(s0) | 0.9000 | 0.2000 |\n+---+---+---+'
    block=root('A','0.3000','0.7000')+'\n\n'+child
    prompt='system example ignored\n'+MARK+'\n\n'+block+'\n\n## Query\n\nP(B=s1 | A=s0)\n\n## Output Format\n'
    row={'bn_uuid':'test','query_uuid':'q','target':'{"B":"s1"}','evidence':'{"A":"s0"}','probability':.80003}
    result=export([row],[{'query_uuid':'q','full_prompt':prompt}]*2,expected=(1,1))
    assert result['networks'][0]['factors'][1]['a']==[.2,.8,.9,.1]
    assert result['queries']['test'][0]['target']=={'B':1}
    for bad in [prompt.replace('0.8000','__import__("os")'),prompt.replace('A(s1) | A(s0)','A(s0) | A(s0)'),prompt.replace('P(B=s1','P(B=s0'),prompt.replace('0.8000','0.7000')]:
        try: export([row],[{'query_uuid':'q','full_prompt':bad}],expected=(1,1))
        except ValueError: pass
        else: raise AssertionError('malformed input accepted')
    print('PROMPT PARSER SELF-TEST PASS (4 negative cases)',flush=True)
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true'); p.add_argument('--download',action='store_true'); p.add_argument('--queries'); p.add_argument('--experiments'); p.add_argument('--out',default='bnqmark_rounded_input.json'); a=p.parse_args(); self_test()
    if a.self_test: return
    start=time.monotonic()
    if a.download:
        from huggingface_hub import hf_hub_download
        for key in ('queries','experiments'):
            print('Downloading',key,'(no bns pickle)',flush=True); setattr(a,key,hf_hub_download(DATASET,f'data/{key}/train.parquet',repo_type='dataset',revision=REV))
    if not a.queries or not a.experiments: p.error('supply --download or both parquet paths')
    import pyarrow.parquet as pq
    queries=pq.read_table(a.queries,columns=['bn_uuid','query_uuid','target','evidence','probability']).to_pylist()
    def stream():
        f=pq.ParquetFile(a.experiments); n=0
        for b in f.iter_batches(batch_size=64,columns=['query_uuid','full_prompt']):
            yield from b.to_pylist(); n+=len(b); elapsed=time.monotonic()-start; print(f'{n}/{f.metadata.num_rows} prompt rows elapsed={elapsed:.1f}s',flush=True)
    def file_hash(path):
        h=hashlib.sha256()
        with open(path,'rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
        return h.hexdigest()
    out=export(queries,stream()); out['provenance']['sha256']={k:file_hash(getattr(a,k)) for k in ('queries','experiments')}
    Path(a.out).write_text(json.dumps(out,allow_nan=False),encoding='utf-8'); print('Wrote',a.out,flush=True)
if __name__=='__main__': main()
