"use strict";
function experiment(){
const started=Date.now(), D=12,G=8,N=8,T=96, arms=["culture","replay","scratch","last","nn","pca","raw","oracle"];
function rng(s){return ()=>{s=(s+0x6D2B79F5)|0;let t=Math.imul(s^s>>>15,1|s);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296}}
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0), norm=a=>Math.sqrt(dot(a,a)), mul=(a,k)=>a.map(x=>x*k), unit=a=>mul(a,1/Math.max(1e-12,norm(a))), add=(a,b)=>a.map((x,i)=>x+b[i]), zero=()=>Array(D).fill(0);
const normal=r=>Math.sqrt(-2*Math.log(Math.max(r(),1e-12)))*Math.cos(2*Math.PI*r());
const vec=r=>unit(Array.from({length:D},()=>normal(r)));
function nearest(v,vs){let i=-1,b=-1,s=0;for(let j=0;j<vs.length;j++){let q=dot(v,vs[j]);if(Math.abs(q)>b){b=Math.abs(q);s=q;i=j}}return [i,b,s]}
function ingest(cs,x){let v=unit(x),[i,b,s]=nearest(v,cs.map(c=>unit(c.sum)));if(b>=.82){cs[i].sum=add(cs[i].sum,mul(v,Math.sign(s)));cs[i].n++}else cs.push({sum:v,n:1});}
function fit(rows){let c=[];rows.forEach(x=>ingest(c,x));return c}
const axes=c=>c.filter(x=>x.n>=2).map(x=>unit(x.sum));
function projection(x,vs){let [i]=nearest(x,vs);return i<0?zero():mul(vs[i],dot(x,vs[i]))}
function pca(rows){let A=Array.from({length:D},(_,i)=>Array.from({length:D},(_,j)=>rows.reduce((s,x)=>s+x[i]*x[j],0)/rows.length)),vs=[];for(let k=0;k<D;k++){let v=unit(Array.from({length:D},(_,i)=>Math.sin((i+1)*(k+1)*1.71)+.03));for(let n=0;n<64;n++)v=unit(A.map(a=>dot(a,v)));let l=dot(v,A.map(a=>dot(a,v)));if(l<=2.5*.12**2)break;vs.push(v);A=A.map((a,i)=>a.map((x,j)=>x-l*v[i]*v[j]));}return vs}
const allProj=(x,vs)=>vs.reduce((y,v)=>add(y,mul(v,dot(v,x))),zero());
function sample(r,b,lo,hi,noise,compound=false){let i=Math.floor(r()*b.length),j=(i+1+Math.floor(r()*(b.length-1)))%b.length;let strength=()=> (r()<.5?-1:1)*(lo+(hi-lo)*r());let y=mul(b[i],strength());if(compound)y=add(y,mul(b[j],strength()));let x=add(y,Array.from({length:D},()=>normal(r)*noise));return {x,y,i}}
function score(test,p){let e=0,d=0;for(let {x,y,i} of test){let v=p(x,i);e+=dot(add(v,mul(y,-1)),add(v,mul(y,-1)));d+=dot(y,y)}return e/d}
function assert(x,m){if(!x)throw Error(m)}
const e1=zero();e1[0]=1;const e2=zero();e2[1]=1;let st=fit([e1,mul(e1,-1),e2,e2]);assert(st.length===2&&axes(st).length===2,"signed cluster");assert(score([{x:e1,y:e1,i:0}],x=>projection(x,axes(st)))<1e-12,"projection");
let chains=[],sourceMs=0,testMs=0,parity=0;
for(let seed=25001;seed<=25032;seed++){
 let r=rng(seed),k=3+Math.floor(r()*4),b=[];while(b.length<k){let v=vec(r);if(nearest(v,b)[1]<.75)b.push(v)}
 let t=Date.now(),rows=Array.from({length:G*N},()=>sample(r,b,.8,2.4,.12).x);sourceMs+=Date.now()-t;
 t=Date.now();let q=rng(seed+100000),b2=[];while(b2.length<k){let v=vec(q);if(nearest(v,b2)[1]<.75)b2.push(v)}let tests=[Array.from({length:T},()=>sample(q,b,2,4,.12)),Array.from({length:T},()=>sample(q,b,.4,1.2,.18)),Array.from({length:T},()=>sample(q,b2,2,4,.12)),Array.from({length:T},()=>sample(q,b,.8,2.4,.12,true))];testMs+=Date.now()-t;
 let cs=[],generations=[];
 for(let g=1;g<=G;g++){
 let history=rows.slice(0,g*N),own=history.slice(-N),last=history.slice(-2*N),result={},models={}; 
 for(let arm of arms.slice(seed%arms.length).concat(arms.slice(0,seed%arms.length))){
 let t=Date.now(),vs=[],pred,bytes=0;
 if(arm==="culture"){own.forEach(x=>ingest(cs,x));vs=axes(cs);pred=x=>projection(x,vs);bytes=cs.length*(D+1)*8}
 if(arm==="replay"){let c=fit(history);models.replay=c;vs=axes(c);pred=x=>projection(x,vs);bytes=history.length*D*8}
 if(arm==="scratch"||arm==="last"){vs=axes(fit(arm==="scratch"?own:last));pred=x=>projection(x,vs)}
 if(arm==="nn"){vs=history.map(unit);pred=x=>projection(x,vs);bytes=history.length*D*8}
 if(arm==="pca"){vs=pca(history);pred=x=>allProj(x,vs);bytes=history.length*D*8}
 if(arm==="raw")pred=x=>x;
 if(arm==="oracle")pred=(x,i)=>mul(b[i],dot(x,b[i]));
 let fitMs=Date.now()-t;t=Date.now();
 let errors=tests.map((test,i)=>i>=2&&arm==="oracle"?null:score(test,pred));
 let evalMs=Date.now()-t;result[arm]={errors,fitMs,evalMs,bytes,rank:vs.length};
 }
 assert(JSON.stringify(cs)===JSON.stringify(models.replay),"replay mismatch");assert(JSON.stringify(result.culture.errors)===JSON.stringify(result.replay.errors),"score parity");parity++;
 let vs=axes(cs),recall=b.filter(v=>nearest(v,vs)[1]>=.90).length/k,precision=vs.length?vs.filter(v=>nearest(v,b)[1]>=.90).length/vs.length:0;
 generations.push({g,recall,precision,arms:result});
 }chains.push({seed,k,generations});
}
let mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const curve=Array.from({length:G},(_,i)=>({g:i+1,recall:mean(chains.map(c=>c.generations[i].recall)),precision:mean(chains.map(c=>c.generations[i].precision)),arms:Object.fromEntries(arms.map(a=>[a,{nmse:[0,1,2,3].map(j=>a==="oracle"&&j>=2?null:mean(chains.map(c=>c.generations[i].arms[a].errors[j]))),bytes:mean(chains.map(c=>c.generations[i].arms[a].bytes)),fitMs:chains.reduce((s,c)=>s+c.generations[i].arms[a].fitMs,0),evalMs:chains.reduce((s,c)=>s+c.generations[i].arms[a].evalMs,0)}]))}));
let br=rng(25099);const contrasts={};for(let a of ["scratch","last","nn","pca","raw"]){let v=chains.map(c=>{let z=c.generations[G-1].arms;return mean([0,1].map(j=>z[a].errors[j]-z.culture.errors[j]))});let bs=Array.from({length:5000},()=>mean(Array.from({length:v.length},()=>v[Math.floor(br()*v.length)]))).sort((a,b)=>a-b);contrasts[a]={delta:mean(v),ci:[bs[125],bs[4875]]}}
return {config:{D,G,N,T,seeds:[25001,25032],arms},selftest:"pass",parity,sourceMs,testMs,wallMs:Date.now()-started,curve,contrasts,chains};
}
const report=experiment(); console.log(JSON.stringify({wallMs:report.wallMs,parity:report.parity,curve:report.curve,contrasts:report.contrasts})); require("node:fs").writeFileSync(process.argv[2]||"v025_report.json",JSON.stringify(report));
