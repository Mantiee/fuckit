"use strict";
function experiment(){
 const now=()=>Date.now(),start=now(),seeds=[211,212,213],sizes=[10,14],report={status:"PENDING",scope:"Synthetic same-information algebra diagnostic; no external benchmark or GPU",sources:[],targets:[],negative:[]};
 function rng(seed){let s=seed>>>0;return n=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)%n}}
 function shuffle(a,r){for(let i=a.length-1;i>0;i--){let j=r(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
 function pop(x){let c=0;while(x){x&=x-1;c++}return c}
 function parity(x){let c=0;while(x){x&=x-1n;c^=1}return c}
 function masks(n,d){return Array.from({length:(1<<n)-1},(_,i)=>i+1).filter(x=>pop(x)<=d)}
 function layer(n,kind,r){const p=shuffle(Array.from({length:n},(_,i)=>i),r);
   if(kind==="shear"){const controls=p.slice(0,n/2),gates=p.slice(n/2).map(t=>{let b=shuffle(controls.slice(),r);return[t,b[0],b[1]]});return x=>{for(let[t,i,j] of gates)if((x>>>i&1)&&(x>>>j&1))x^=1<<t;return x}}
   const pairs=[];for(let i=1;i+1<n;i+=2)pairs.push([p[i],p[i+1]]);return x=>{if(x>>>p[0]&1)for(let[i,j]of pairs)if((x>>>i^x>>>j)&1)x^=(1<<i)|(1<<j);return x}
 }
 function world(n,outer,inner,r,bad){let m=Array.from({length:n},(_,i)=>1<<i);for(let k=0;k<8*n;k++){let i=r(n),j=r(n);if(i!==j)m[i]^=m[j]}return {step(x,a){let z=inner(outer(x));if(!bad||a!==0||(z>>>1&1))z^=m[a];return outer(inner(z))}}}
 function data(n,w,r){let t=now(),sample=k=>Array.from({length:n},(_,a)=>Array.from({length:k},()=>{let x=r(1<<n);return[x,w.step(x,a)]}));let train=sample(n===10?96:128),guard=sample(64),goals=Array.from({length:64},()=>[r(1<<n),r(1<<n)]);return{train,guard,goals,observations:n*(train[0].length+64),acquisition_ms:now()-t}}
 function monomialFeature(ms,prior=x=>x){let bits=ms.map((_,i)=>1n<<BigInt(i));return x=>{let z=prior(x),v=0n;for(let i=0;i<ms.length;i++)if((z&ms[i])===ms[i])v|=bits[i];return v}}
 function fit(n,d,M,feature){
   let t=now(),bits=Array.from({length:M},(_,i)=>1n<<BigInt(i)),indexes=new Map(bits.map((v,i)=>[v,i])),rows=Array(M).fill(0n),cache=new Map();
   const phi=x=>{if(!cache.has(x))cache.set(x,feature(x));return cache.get(x)};
   const add=v=>{while(v){let i=indexes.get(v&-v);if(rows[i])v^=rows[i];else{rows[i]=v;break}}};
   for(const g of d.train){let ref=phi(g[0][0])^phi(g[0][1]);for(let[x,y]of g)add(phi(x)^phi(y)^ref)}
   let free=rows.flatMap((v,i)=>v?[]:[i]),stats={dictionary:M,nullity:free.length,rank:M-free.length};
   const fail=reason=>({ok:false,reason,...stats,fit_ms:now()-t});
   if(free.length!==n)return fail("coordinate_dimension");
   let coefficients=free.map(j=>{let w=bits[j];for(let i=M-1;i>=0;i--)if(rows[i]&&parity(rows[i]&w))w^=bits[i];return w});
   const encode=x=>{let v=phi(x),z=0;for(let i=0;i<n;i++)z|=parity(coefficients[i]&v)<<i;return z};
   let effects=d.train.map(g=>encode(g[0][0])^encode(g[0][1])),basis=Array(n).fill(null);
   for(let a=0;a<n;a++){let x=effects[a],v=1<<a;for(let i=0;i<n&&x;i++)if(x>>>i&1){if(basis[i]){x^=basis[i][0];v^=basis[i][1]}else{basis[i]=[x,v];break}}}
   if(basis.some(x=>!x))return fail("action_rank");
   for(let a=0;a<n;a++)for(let[x,y]of d.guard[a])if((encode(x)^encode(y))!==effects[a])return fail("guard_counterexample");
   function plan(x,y){let v=encode(x)^encode(y),w=0;for(let i=0;i<n;i++)if(v>>>i&1){v^=basis[i][0];w^=basis[i][1]}if(v)throw Error("bad solve");return w}
   return{ok:true,coefficients,encode,plan,...stats,fit_ms:now()-t}
 }
 function direct(n,d){let t=now(),attempts=[],m;for(let k=2;k<=4;k++){let ms=masks(n,k);m=fit(n,d,ms.length,monomialFeature(ms));attempts.push({degree:k,dictionary:ms.length,ok:m.ok,reason:m.reason||null,fit_ms:m.fit_ms});if(m.ok)break}return{...m,attempts,fit_ms:now()-t}}
 function extract(ms,coeffs){return coeffs.map(w=>ms.filter((_,i)=>(w>>BigInt(i))&1n))}
 function evalPoly(p,x){let v=0;for(let m of p)if((x&m)===m)v^=1;return v}
 function sourceEncoder(polys){return x=>polys.reduce((z,p,i)=>z|(evalPoly(p,x)<<i),0)}
 function multiply(a,b){let s=new Set();for(let x of a)for(let y of b){let m=x|y;if(s.has(m))s.delete(m);else s.add(m)}return[...s].sort((a,b)=>a-b)}
 function expand(ms,polys){return ms.map(m=>{let p=[0];for(let i=0;i<polys.length;i++)if(m>>>i&1)p=multiply(p,polys[i]);return p})}
 function expandedFeature(ps){let bits=ps.map((_,i)=>1n<<BigInt(i));return x=>{let v=0n;for(let i=0;i<ps.length;i++)if(evalPoly(ps[i],x))v|=bits[i];return v}}
 function test(n,m,w,d){let t=now(),plans=[],success=0,steps=0;if(m.ok)for(let[x,y]of d.goals){let p=m.plan(x,y),z=x;plans.push(p);for(let i=0;i<n;i++)if(p>>>i&1){z=w.step(z,i);steps++}if(z===y)success++}let{encode,plan,coefficients,...s}=m;return{...s,plans,success,goals:d.goals.length,execution_steps:steps,verify_ms:now()-t}}
 for(let n of sizes)for(let seed of seeds){
   let r=rng(seed*1009+n*17),outer=layer(n,"shear",r),sw=world(n,outer,x=>x,r,false),sd=data(n,sw,rng(seed*10007+n)),ms=masks(n,2),st=now(),sm=fit(n,sd,ms.length,monomialFeature(ms)),poly=sm.ok?extract(ms,sm.coefficients):null;
   let sourceFit=now()-st,sourceTest=test(n,sm,sw,sd);report.sources.push({n,seed,observations:sd.observations,acquisition_ms:sd.acquisition_ms,source_fit_ms:sourceFit,...sourceTest});if(!sm.ok)throw Error("source failed "+n+"/"+seed);
   const encoder=sourceEncoder(poly);
   // Independent symbolic expansion once per source, charged to each using it.
   let t=now(),ps=expand(ms,poly),support=[...new Set(ps.flat())].sort((a,b)=>a-b),compile=now()-t;
   for(let rep=0;rep<3;rep++){
     let family=rep===1?"fredkin":"shear",bad=rep===2,rr=rng(seed*100003+n*1009+rep*97),w=world(n,outer,layer(n,family,rr),rr,bad),d=data(n,w,rng(seed*77003+n*1001+rep*93)),nested=monomialFeature(ms,encoder),expanded=expandedFeature(ps);
     let checkStart=now(),checked=0;for(let group of d.guard)for(let[x,y]of group){if(nested(x)!==expanded(x)||nested(y)!==expanded(y))throw Error("symbolic expansion parity failed");checked+=2}let parity_ms=now()-checkStart;
     let jobs=[["adaptive",()=>direct(n,d)],["composed",()=>fit(n,d,ms.length,nested)],["expanded",()=>fit(n,d,ps.length,expanded)],["sparse_support",()=>fit(n,d,support.length,monomialFeature(support))]],k=(n+seed+rep)%4,results={};for(let[a,fn]of jobs.slice(k).concat(jobs.slice(0,k)))results[a]=test(n,fn(),w,d);
     let a=results.composed,b=results.expanded;if(a.ok!==b.ok||a.rank!==b.rank||a.nullity!==b.nullity||JSON.stringify(a.plans)!==JSON.stringify(b.plans)||a.success!==b.success)throw Error("same-span mismatch");
     (bad?report.negative:report.targets).push({n,seed,family,observations:d.observations,acquisition_ms:d.acquisition_ms,expansion_ms_per_source:compile,expanded_terms:ps.reduce((s,p)=>s+p.length,0),sparse_support_size:support.length,parity_checks:checked,parity_ms,results});
   }
 }
 report.wall_ms=now()-start;report.status=report.sources.every(x=>x.success===64)&&report.targets.every(x=>["adaptive","composed","expanded","sparse_support"].every(a=>x.results[a].success===64))&&report.negative.every(x=>Object.values(x.results).every(m=>!m.ok))?"TECHNICAL_PASS_EQUIVALENT_CLASSICAL":"TECHNICAL_FAIL";
 return report;
}
const report=experiment();
require("fs").writeFileSync("fuckit_v010b_report.json",JSON.stringify(report,null,2)+"\n");
console.log(JSON.stringify(report,null,2));
