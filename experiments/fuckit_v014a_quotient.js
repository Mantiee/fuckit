// v0.14a nonlinear quotient synthesis, Node >=18
const fs=require('node:fs');const {performance}=require('node:perf_hooks');
function rng(seed){return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296}}
function generate(nx,ny,bad,r){let X=1<<nx,Y=1<<ny,K=bad?3:2;
let labels=Array.from({length:X},()=>Math.floor(r()*K));for(let i=0;i<K;i++)labels[i]=i;
let dec=Array.from({length:K},()=>Uint8Array.from({length:Y},()=>r()<.5?0:1));
for(let i=0;i<K;i++)for(let j=0;j<K;j++)dec[i][j]=+(i===j);
let f=Uint8Array.from({length:X*Y},(_,i)=>dec[labels[Math.floor(i/Y)]][i%Y]);
return {X,Y,f}}
function discover(D,arm){let {X,Y,f}=D,reads=0;const get=(x,y)=>{reads++;return f[x*Y+y]},h=new Uint8Array(X),reps=[];
function different(x,z){for(let y=0;y<Y;y++)if(get(x,y)!==get(z,y))return y;return -1}
if(arm==='full'){let seen=new Map();for(let x=0;x<X;x++){let key='';for(let y=0;y<Y;y++)key+=get(x,y);if(!seen.has(key)){seen.set(key,reps.length);reps.push(x);if(reps.length===3)return {reps,reads}}h[x]=seen.get(key)}}
if(arm==='lazy'){for(let x=0;x<X;x++){let j=0;for(;j<reps.length;j++)if(different(x,reps[j])===-1)break;if(j===reps.length)reps.push(x);if(reps.length===3)return {reps,reads};h[x]=j}}
if(arm==='refine'){let witnesses=[];while(true){let seen=new Map();reps.length=0;for(let x=0;x<X;x++){let key='';for(let y of witnesses)key+=get(x,y);if(!seen.has(key)){seen.set(key,reps.length);reps.push(x);if(reps.length===3)return {reps:[...reps],reads}}h[x]=seen.get(key)}
let witness=-1;for(let x=0;x<X;x++){if(x===reps[h[x]])continue;witness=different(x,reps[h[x]]);if(witness>=0)break}if(witness===-1)break;witnesses.push(witness)}}
let dec=reps.map(x=>Uint8Array.from({length:Y},(_,y)=>get(x,y)));return {h,dec,reads}}
function check(D,R){let reads=0,{X,Y,f}=D;const get=(x,y)=>{reads++;return f[x*Y+y]};if(R.reps){if(R.reps.length!==3)throw Error('reject certificate length');for(let i=0;i<3;i++)for(let j=i+1;j<3;j++){let found=false;for(let y=0;y<Y;y++)if(get(R.reps[i],y)!==get(R.reps[j],y)){found=true;break}if(!found)throw Error('reject certificate false')}return {accepted:false,reads}}
for(let x=0;x<X;x++)for(let y=0;y<Y;y++)if(get(x,y)!==R.dec[R.h[x]][y])throw Error('invalid decoder');return {accepted:true,reads}}
function run(){let start=performance.now(),rows=[],generationMs=0;for(const seed of [801,802,803]){let r=rng(seed);for(const n of [5,7,9])for(const bad of [false,true]){let t=performance.now(),D=generate(n,n,bad,r);generationMs+=performance.now()-t;for(const arm of ['full','lazy','refine']){t=performance.now();let R=discover(D,arm),C=check(D,R);if(C.accepted===bad)throw Error('incorrect classification');rows.push({seed,n,bad,arm,accepted:C.accepted,discoveryReads:R.reads,verificationReads:C.reads,totalMs:performance.now()-t})}}console.log(JSON.stringify({seed,completed:rows.length,elapsedMs:performance.now()-start}))}let summary={};for(const arm of ['full','lazy','refine']){let a=rows.filter(x=>x.arm===arm);summary[arm]={correct:a.length,discoveryReads:a.reduce((s,x)=>s+x.discoveryReads,0),verificationReads:a.reduce((s,x)=>s+x.verificationReads,0),totalMs:a.reduce((s,x)=>s+x.totalMs,0)}}
let pass=[801,802,803].every(seed=>{let s=arm=>rows.filter(x=>x.seed===seed&&x.arm===arm).reduce((a,b)=>[a[0]+b.discoveryReads,a[1]+b.totalMs],[0,0]);let c=s('refine');return ['full','lazy'].every(arm=>{let b=s(arm);return b[0]>=2*c[0]&&b[1]>=2*c[1]})});return {rows,summary,generationMs,wallMs:performance.now()-start,decision:pass?'PASS':'NO_GO_SCALE'}}
if(require.main===module)fs.writeFileSync('fuckit_v014a_report.json',JSON.stringify(run(),null,2));module.exports={run};
