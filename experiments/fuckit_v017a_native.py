import json,time,statistics
from pathlib import Path
import numpy as np
import numba as nb
DATA=[('comp',10,30,5,[1,4,5,128,132,32,36,2,3,16,18,8,10,12,15,256,264,384,396,64,72,80,90,96,108,512,576,768,840],'19255152','d2631ae6','9840070722846720'),('max',22,60,6,[16,256,272,1,64,65,80,4,5,1024,1028,1088,1093,1280,1360,32,48,512,544,768,816,2,3,128,130,160,192,195,240,8,10,12,15,2048,2056,2176,2186,2560,2720,3072,3084,3264,3279,3840,4080,16384,262144,278528,1048576,1310720,4096,32768,36864,49152,524288,557056,786432,835584,8192,12288,131072,139264,65536,73728,98304,110592,2097152,2162688,2228224,2301952,2621440,2719744,3145728,3932160,262400,1049600,1312000,524800,787200,8194,131200,139394,65544,73738,2099200,2164744,2230400,2304138,2624000,3148800,3936000],'c3dce7c','c6a68651','206829646435704880299088281600'),('add',22,286,11,[2,16,18,8,4,6,1,32,33,36,40,48,54,1024,4096,5120,64,512,576,2048,3072,256,128,192,8192,8224,65536,1048576,1114112,131072,196608,2097152,2228224,3145728,3342336,16384,262144,278528,32768,49152,524288,557056,786432,835584,2097168,524292,1052672,131584,264192,32896],'d269d839','24576d1b','27623434834984501555403649293913795700234607263525342774914533605969201227901875058190983574323200')]
def fnv(a):
 h=2166136261
 for c in json.dumps(a,separators=(',',':')).encode(): h=((h^c)*16777619)&0xffffffff
 return format(h,'x')
@nb.njit
def zeta(k,es,ms):
 N=1<<k; a=np.zeros(N,np.int32)
 for i in range(len(es)):
  e=es[i]; s=e
  while True:
   a[s]+=ms[i]
   if s==0:break
   s=(s-1)&e
 b=1
 while b<N:
  for i in range(0,N,2*b):
   for j in range(i,i+b):a[j+b]+=a[j]
  b*=2
 hist=np.zeros(a[N-1]+1,np.int64)
 for i in range(N):
  x=i; p=k&1
  while x:
   p^=1; x&=x-1
  hist[a[i]]+=1-2*p
 return hist

def run():
 t=time.perf_counter();zeta(1,np.array([0,1],np.int64),np.array([1,1],np.int64));compile_s=time.perf_counter()-t
 rows=[]
 for name,k,free,blocks,es,ih,th,ref in DATA:
  e=[0]+es;m=[81]+[1]*len(es);assert fnv(list(map(list,zip(e,m))))==ih
  times=[]
  for i in range(5):
   t=time.perf_counter();a=zeta(k,np.array(e,np.int64),np.array(m,np.int64)); terms=[[j,int(v)] for j,v in enumerate(a) if v]; count=str(sum(c*x**blocks for x,c in terms)<<free); dt=time.perf_counter()-t
   assert fnv(terms)==th and count==ref;times.append(dt)
  row=dict(name=name,seconds=times,median_s=statistics.median(times),terms=len(terms),count=count,entries=1<<k);rows.append(row);print(row,flush=True)
 report=dict(compile_s=compile_s,rows=rows,numba=nb.__version__,numpy=np.__version__,scope='post-discovery scalar stage; single CPU thread; five repeats; FNV input and coefficient parity')
 Path(__file__).with_name('native_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
if __name__=='__main__':run()
