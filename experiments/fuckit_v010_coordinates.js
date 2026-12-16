"use strict";
function experiment() {
  const N=10, SIZE=1<<N, SEEDS=[101,102,103], FAMILIES=["shear","fredkin"];
  const now=()=>Date.now();
  function rng(seed){let s=seed>>>0;return n=>{s^=s<<13;s^=s>>>17;s^=s<<5;return (s>>>0)%n}}
  function shuffle(a,r){for(let i=a.length-1;i>0;i--){let j=r(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
  function layer(kind,r){const a=shuffle(Array.from({length:N},(_,i)=>i),r);
    if(kind==="shear"){const controls=a.slice(0,5),gates=a.slice(5).map(t=>{let b=shuffle(controls.slice(),r);return [t,b[0],b[1]]});return x=>{for(const [t,i,j] of gates)if(((x>>>i)&1)&&((x>>>j)&1))x^=1<<t;return x}}
    const control=a[0],pairs=[[a[1],a[2]],[a[3],a[4]],[a[5],a[6]],[a[7],a[8]]];return x=>{if((x>>>control)&1)for(const [i,j] of pairs)if(((x>>>i)^(x>>>j))&1)x^=(1<<i)|(1<<j);return x}
  }
  function world(outer,inner,r,bad=false){
    const moves=Array.from({length:N},(_,i)=>1<<i);
    for(let k=0;k<8*N;k++){let i=r(N),j=r(N);if(i!==j)moves[i]^=moves[j]}
    const E=x=>outer(inner(x)),D=x=>inner(outer(x));
    return {step:(x,a)=>{let z=D(x);if(!bad||a!==0||((z>>>1)&1))z^=moves[a];return E(z)}}
  }
  function data(w,r){let t=now();const sample=k=>Array.from({length:N},(_,a)=>Array.from({length:k},()=>{let x=r(SIZE);return [x,w.step(x,a)]}));const train=sample(64),guard=sample(32),goals=Array.from({length:32},()=>[r(SIZE),r(SIZE)]);return {train,guard,goals,acquisition_ms:now()-t,observations:N*96}}
  function pop(x){let c=0;while(x){x&=x-1;c++}return c}
  const parity=x=>{let p=0;while(x){x&=x-1n;p^=1}return p};
  function dict(deg){const masks=Array.from({length:SIZE-1},(_,i)=>i+1).filter(x=>pop(x)<=deg);const bits=masks.map((_,i)=>1n<<BigInt(i));return {masks,bits}}
  function learn(data,degree,prior=x=>x){
    const started=now(),{masks,bits}=dict(degree),M=masks.length,cache=new Map();
    function phi(x){if(cache.has(x))return cache.get(x);let z=prior(x),v=0n;for(let i=0;i<M;i++)if((z&masks[i])===masks[i])v|=bits[i];cache.set(x,v);return v}
    const rows=Array(M).fill(0n);
    function add(row){for(let i=0;i<M&&row;i++)if(row&bits[i]){if(rows[i])row^=rows[i];else{rows[i]=row;return}}}
    const diff=(x,y)=>phi(x)^phi(y);
    const refs=data.train.map(group=>diff(...group[0]));
    for(let a=0;a<N;a++)for(const [x,y] of data.train[a])add(diff(x,y)^refs[a]);
    const free=rows.map((v,i)=>v?null:i).filter(v=>v!==null);
    const stats={degree,dictionary:M,nullity:free.length,rank:M-free.length};
    if(free.length!==N)return {ok:false,reason:"coordinate_dimension",...stats,fit_ms:now()-started};
    const coefficients=free.map(j=>{let w=bits[j];for(let i=M-1;i>=0;i--)if(rows[i]&&parity(rows[i]&w))w^=bits[i];return w});
    function encode(x){let p=phi(x),v=0;for(let i=0;i<N;i++)v|=parity(coefficients[i]&p)<<i;return v}
    const effects=data.train.map(group=>encode(group[0][0])^encode(group[0][1]));
    return certify(encode,effects,data,stats,started);
  }
  function certify(encode,effects,data,stats,started){
    const rows=Array(N).fill(null);
    for(let a=0;a<N;a++){let x=effects[a],v=1<<a;for(let i=0;i<N&&x;i++)if((x>>>i)&1){if(rows[i]){x^=rows[i][0];v^=rows[i][1]}else{rows[i]=[x,v];break}}}
    if(rows.some(x=>x===null))return {ok:false,reason:"action_rank",...stats,fit_ms:now()-started};
    for(let a=0;a<N;a++)for(const [x,y] of data.guard[a])if((encode(x)^encode(y))!==effects[a])return {ok:false,reason:"guard_counterexample",...stats,fit_ms:now()-started};
    function plan(x,y){let v=encode(x)^encode(y),w=0;for(let i=0;i<N;i++)if((v>>>i)&1){v^=rows[i][0];w^=rows[i][1]}if(v)throw Error("bad solve");return w}
    return {ok:true,encode,effects,plan,...stats,fit_ms:now()-started};
  }
  function reuse(data,source){const t=now();if(!source.ok)return {ok:false,reason:"source_failed",fit_ms:now()-t};const encode=source.encode,effects=data.train.map(g=>encode(g[0][0])^encode(g[0][1]));for(let a=0;a<N;a++)for(const [x,y] of data.train[a])if((encode(x)^encode(y))!==effects[a])return {ok:false,reason:"fit_counterexample",fit_ms:now()-t};return certify(encode,effects,data,{degree:0,dictionary:N},t)}
  function test(model,w,data){let t=now(),success=0,steps=0;if(model.ok){for(const [x,y] of data.goals){let s=x,plan=model.plan(x,y);for(let a=0;a<N;a++)if((plan>>>a)&1){s=w.step(s,a);steps++}if(s===y)success++}}const {encode,effects,plan,...stats}=model;return {...stats,goals:data.goals.length,success,execution_steps:steps,verification_ms:now()-t}}
  const report={status:"UNQUALIFIED",n:N,seeds:SEEDS,source:[],targets:[],negative:[],scope:"Synthetic exact finite-field technical qualification; not benchmark superiority. JS coarse wall times, no GPU."};const start=now();
  for(const seed of SEEDS){
    const r=rng(seed*1009+17),outer=layer("shear",r),sourceWorld=world(outer,x=>x,r),sourceData=data(sourceWorld,rng(seed*10007+11)),source=learn(sourceData,2);
    report.source.push({seed,acquisition_ms:sourceData.acquisition_ms,observations:sourceData.observations,...test(source,sourceWorld,sourceData)});
    for(let f=0;f<FAMILIES.length;f++)for(let rep=0;rep<3;rep++){
      const bad=rep===2,rr=rng(seed*100000+f*1000+rep*97+19),inner=layer(FAMILIES[f],rr),w=world(outer,inner,rr,bad),d=data(w,rng(seed*77003+f*1001+rep*93+7));
      const results={};
      const jobs=[["direct_degree2",()=>learn(d,2)],["direct_degree4",()=>learn(d,4)],["reuse_only",()=>reuse(d,source)],["composed",()=>source.ok?learn(d,2,source.encode):{ok:false,reason:"source_failed",fit_ms:0}]];
      // Rotate job order by seed and replicate, not by results.
      const k=(seed+f+rep)%jobs.length;for(const [name,fn] of jobs.slice(k).concat(jobs.slice(0,k)))results[name]=test(fn(),w,d);
      (bad?report.negative:report.targets).push({seed,family:FAMILIES[f],rep,acquisition_ms:d.acquisition_ms,observations:d.observations,results});
    }
  }
  report.wall_ms=now()-start;
  report.status=report.source.every(x=>x.success===32)&&report.targets.every(x=>x.results.composed.success===32&&x.results.direct_degree4.success===32)&&report.negative.every(x=>!x.results.composed.ok)?"TECHNICAL_PASS":"TECHNICAL_FAIL";
  return report;
}
const report=experiment();
const fs=require("fs");
fs.writeFileSync("fuckit_v010_report.json",JSON.stringify(report,null,2)+"\n");
console.log(JSON.stringify(report,null,2));
