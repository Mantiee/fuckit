import json,time,sys,hashlib
from pathlib import Path
import numpy as np
import numba as nb
from numba import njit,prange
P=65521
ABC='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_'
REF={'Grids_11':('4907004e','df73f4c8',37282),'Grids_13':('cd6778ea','e1f63532',57303),'Grids_14':('dd04be0b','1f8a244e',16419)}
def fnv(s):
 h=2166136261
 for c in s.encode():h=((h^c)*16777619)&0xffffffff
 return format(h,'x')
@njit
def rowweights(u,h):
 w=u.shape[0]; n=1<<w; a=np.ones((w,n),np.int64)
 for r in range(w):
  for x in range(n):
   z=1
   for c in range(w):
    s=(x>>c)&1;t=(x>>((c+1)%w))&1
    z=z*u[r,c,s]%P;z=z*h[r,c,s^t]%P
   a[r,x]=z
 return a
@njit(parallel=True)
def solve(u,h,v):
 w=u.shape[0];n=1<<w;rw=rowweights(u,h);s=np.empty(n,np.int64)
 for q in prange(n):
  a=np.zeros(n,np.int64);a[q]=rw[0,q]
  for r in range(1,w):
   for c in range(w):
    b=1<<c;p=v[r-1,c,0];z=v[r-1,c,1]
    for k in range(0,n,2*b):
     for i in range(k,k+b):
      x=a[i];y=a[i+b];a[i]=(p*x+z*y)%P;a[i+b]=(z*x+p*y)%P
   for x in range(n):a[x]=a[x]*rw[r,x]%P
  z=0
  for x in range(n):
   a0=a[x]
   for c in range(w):a0=a0*v[w-1,c,((x^q)>>c)&1]%P
   z=(z+a0)%P
  s[q]=z
 return s

def brute(u,h,v):
 w=u.shape[0];out=np.zeros(1<<w,np.int64)
 for x in range(1<<(w*w)):
  z=1
  for r in range(w):
   for c in range(w):
    b=(x>>(r*w+c))&1;h1=(x>>(r*w+(c+1)%w))&1;v1=(x>>(((r+1)%w)*w+c))&1
    z=z*int(u[r,c,b])%P;z=z*int(h[r,c,b^h1])%P;z=z*int(v[r,c,b^v1])%P
  q=x&((1<<w)-1);out[q]=(out[q]+z)%P
 return out

def main():
 t=time.perf_counter();p=Path(sys.argv[1]);data=[json.loads(l) for l in p.read_text().splitlines()];nets=[]
 for r in data:
  s=r['packed'];assert fnv(s)==r['hash'] and len(s)==1800
  a=np.array([ABC.index(s[i])*4096+ABC.index(s[i+1])*64+ABC.index(s[i+2]) for i in range(0,len(s),3)],np.int64).reshape(3,10,10,2);assert a.max()<P;nets.append((r['name'],a))
 load=time.perf_counter()-t;nb.set_num_threads(1);a=nets[0][1][:,:2,:2].copy();t=time.perf_counter();assert np.array_equal(solve(*a),brute(*a));comp=time.perf_counter()-t;print('selftest passed, compile seconds',comp,flush=True)
 rows=[];t=time.perf_counter();threads=min(5,nb.config.NUMBA_NUM_THREADS)
 for n in sorted(set([1,threads])):
  nb.set_num_threads(n)
  for name,(u,h,v) in nets:
   for sweep,arrays in [('row',(u,h,v)),('column',tuple(np.ascontiguousarray(x.transpose(1,0,2)) for x in (u,v,h)))]:
    start=time.perf_counter();s=solve(*arrays);dt=time.perf_counter()-start;finger=fnv(json.dumps(s.tolist(),separators=(',',':')));z=int(s.sum()%P);assert (finger,z)==(REF[name][sweep=='column'],REF[name][2]);r=dict(name=name,threads=n,sweep=sweep,seconds=dt,hash=finger,residue=z);rows.append(r);print(r,flush=True)
 report=dict(rows=rows,load_s=load,compile_selftest_s=comp,trial_wall_s=time.perf_counter()-t,input_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),numpy=np.__version__,numba=nb.__version__,prime=P);Path(sys.argv[2]).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
