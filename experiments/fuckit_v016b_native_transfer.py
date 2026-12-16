"""Exact (untruncated float64) transfer of the UAI Grids_15 model."""
import argparse, hashlib, json, math, os, time, urllib.request
from pathlib import Path
import numpy as np
import numba as nb
from numba import njit, prange

SOURCE='https://raw.githubusercontent.com/dechterlab/uai-competitions/main/UAI-2014/PE/Grids_15.uai'
BLOB='d9d99945ab73d2750e2493093fff4d4155ac5cab'
REF=671.7392570126933

def load_packed(path):
    lines=Path(path).read_text().splitlines(); h=2166136261
    for c in ''.join(lines).encode(): h=((h^c)*16777619)&0xffffffff
    if h!=0x3bc58c3c or [len(x) for x in lines]!=[354]*19+[234]: raise ValueError('input fingerprint')
    chars='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_'; rows=[]
    for s in lines:
        a=[chars.index(s[i])*4096+chars.index(s[i+1])*64+chars.index(s[i+2]) for i in range(0,len(s),3)]
        rows.append(np.array([x/100000 if x<100000 else (x-100000)/10000 for x in a]).reshape(-1,2))
    return np.stack([r[:20] for r in rows]),np.stack([r[20:39] for r in rows]),np.stack([r[39:] for r in rows[:-1]])

def load_uai(path):
    b=Path(path).read_bytes() if path else urllib.request.urlopen(SOURCE,timeout=30).read()
    if hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()!=BLOB: raise ValueError('source blob')
    t=iter(b.decode().split()); assert next(t)=='MARKOV' and int(next(t))==400
    assert all(int(next(t))==2 for _ in range(400)); m=int(next(t)); scopes=[]
    for _ in range(m): scopes.append([int(next(t)) for _ in range(int(next(t)))])
    u=np.full((20,20,2),np.nan); h=np.full((20,19,2),np.nan); v=np.full((19,20,2),np.nan)
    for s in scopes:
        a=[float(next(t)) for _ in range(int(next(t)))]; i=s[0]; r,c=divmod(i,20)
        if len(s)==1: assert len(a)==2; dest=u[r,c]
        else:
            assert len(s)==2 and len(a)==4 and a[0]==a[3] and a[1]==a[2]
            j=s[1]
            if j==i+1 and c<19: dest=h[r,c]
            elif j==i+20: dest=v[r,c]
            else: raise ValueError('edge')
        assert np.isnan(dest).all(); dest[:]=a[:2]
    assert next(t,None) is None and all(np.isfinite(a).all() for a in (u,h,v))
    return u,h,v

@njit
def row_weights(u,h,r):
    w=u.shape[1]; a=np.empty(1<<w,np.float64); a[0]=u[r,0,0]; a[1]=u[r,0,1]
    for c in range(1,w):
        b=1<<c
        for i in range(b):
            k=(i>>(c-1))&1; x=a[i]; a[i]=x*u[r,c,0]*h[r,c-1,k]; a[i+b]=x*u[r,c,1]*h[r,c-1,1-k]
    return a

@njit(parallel=True)
def advance(a,u,h,v,r):
    w=u.shape[1]; n=a.size
    for c in range(w):
        b=1<<c; p=v[r-1,c,0]; q=v[r-1,c,1]
        for k in prange(n//2):
            i=(k//b)*(2*b)+k%b; x=a[i]; y=a[i+b]; a[i]=p*x+q*y; a[i+b]=q*x+p*y
    weights=row_weights(u,h,r); mx=0.
    for i in prange(n):
        a[i]*=weights[i]; mx=max(mx,a[i])
    for i in prange(n): a[i]/=mx
    return math.log(mx)

def solve(u,h,v):
    t=time.perf_counter(); a=row_weights(u,h,0); scale=0.; last=t; height=u.shape[0]
    for r in range(1,height):
        scale+=advance(a,u,h,v,r); now=time.perf_counter()
        if now-last>=5:
            print(f'row={r+1}/{height} elapsed={now-t:.2f}s ETA={(now-t)*(height-r-1)/r:.2f}s',flush=True); last=now
    return scale+math.log(float(a.sum())),time.perf_counter()-t

def brute(u,h,v):
    w=u.shape[1]; z=0.
    for i in range(1<<(u.shape[0]*w)):
        s=np.array([(i>>j)&1 for j in range(u.shape[0]*w)]).reshape(u.shape[:2]); p=1.
        for r in range(s.shape[0]):
            for c in range(w):
                p*=u[r,c,s[r,c]]
                if c+1<w: p*=h[r,c,s[r,c]^s[r,c+1]]
                if r+1<s.shape[0]: p*=v[r,c,s[r,c]^s[r+1,c]]
        z+=p
    return math.log(z)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--packed'); p.add_argument('--uai'); p.add_argument('--out',default='v016_native_report.json'); args=p.parse_args()
    t=time.perf_counter(); u,h,v=load_packed(args.packed) if args.packed else load_uai(args.uai); load_s=time.perf_counter()-t
    threads=min(nb.config.NUMBA_NUM_THREADS,5); nb.set_num_threads(1); t=time.perf_counter()
    tu=np.ascontiguousarray(u[:2,:2]); th=np.ascontiguousarray(h[:2,:1]); tv=np.ascontiguousarray(v[:1,:2]); tiny,_=solve(tu,th,tv); truth=brute(tu,th,tv); compile_s=time.perf_counter()-t
    assert abs(tiny-truth)<1e-12; print(f'compile+selftest={compile_s:.3f}s',flush=True)
    transpose=(np.ascontiguousarray(u.transpose(1,0,2)),np.ascontiguousarray(v.transpose(1,0,2)),np.ascontiguousarray(h.transpose(1,0,2)))
    trials=[]; t=time.perf_counter()
    for n in sorted(set([1,threads])):
        nb.set_num_threads(n)
        for sweep,arrays in [('row',(u,h,v)),('column',transpose),('row',(u,h,v))]:
            logz,s=solve(*arrays); q=dict(threads=n,sweep=sweep,logZ=logz,seconds=s,error=abs(logz-REF)); trials.append(q); print(json.dumps(q),flush=True); assert q['error']<=1e-9
    result=dict(source_blob=BLOB,input_fingerprint='3bc58c3c' if args.packed else None,load_s=load_s,compile_and_selftest_s=compile_s,selftest_error=abs(tiny-truth),trials=trials,trial_wall_s=time.perf_counter()-t,numba=nb.__version__,numpy=np.__version__,max_threads=threads,reference_logZ=REF)
    Path(args.out).write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
