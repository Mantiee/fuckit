// v0.12a: partition-policy technical qualification, Node >=18
const {performance}=require('node:perf_hooks');
const fs=require('node:fs');
function tree(n,ratio,lo=0){if(n===1)return lo;const k=Math.max(1,Math.min(n-1,Math.floor(n*ratio)));return [lo+k-1,tree(k,ratio,lo),tree(n-k,ratio,lo+k)]}
function depth(t){return typeof t==='number'?0:1+Math.max(depth(t[1]),depth(t[2]))}
function maxEval(t,x){return typeof t==='number'?x[t]:Math.max(maxEval(t[1],x),maxEval(t[2],x))}
function search(t,x,k){let c=0;while(typeof t!=='number'){c++;t=k<x[t[0]]?t[1]:t[2]}return [t,c]}
function rng(seed){return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296}}
function run(){const start=performance.now(),rows=[];for(const seed of [501,502,503]){
const rand=rng(seed),s=performance.now(),source=[];for(const ratio of [.125,.25,.375,.5,.625,.75,.875]){let score=0,checks=0;for(let n=2;n<=15;n++){const t=tree(n,ratio);score+=depth(t);for(let j=0;j<32;j++){const x=Array.from({length:n},()=>Math.floor(rand()*100)-50);if(maxEval(t,x)!==Math.max(...x))throw Error('source');checks++}}source.push({ratio,score,checks})}
source.sort((a,b)=>a.score-b.score||a.ratio-b.ratio);const sourceMs=performance.now()-s,ratio=source[0].ratio;
const data=[];for(let n=16;n<=20;n++){const cases=[];for(let j=0;j<1000;j++){let v=Math.floor(rand()*100)-50;const x=Array.from({length:n},()=>v+=2+Math.floor(rand()*20));for(let i=0;i<=n;i++)cases.push([x,i===0?x[0]-1:i===n?x[n-1]+1:x[i-1]+1,i])}data.push({n,cases})}
for(const arm of ['midpoint','transfer','chain'].sort(()=>0)){const t0=performance.now();let checks=0,predicates=0,maxDepth=0,errors=0;for(const {n,cases} of data){const t=tree(n+1,arm==='transfer'?ratio:arm==='midpoint'?.5:0);maxDepth=Math.max(maxDepth,depth(t));for(const [x,k,y] of cases){const [got,c]=search(t,x,k);checks++;predicates+=c;if(got!==y)errors++}}rows.push({seed,arm,checks,predicates,maxDepth,errors,targetMs:performance.now()-t0,sourceMs:arm==='transfer'?sourceMs:0,ratio:arm==='transfer'?ratio:null});}console.log(JSON.stringify({seed,source,rows:rows.slice(-3),elapsedMs:performance.now()-start}));}
return {rows,wallMs:performance.now()-start,decision:rows.every(r=>!r.errors)&&[501,502,503].every(seed=>{let a=rows.find(r=>r.seed===seed&&r.arm==='midpoint'),b=rows.find(r=>r.seed===seed&&r.arm==='transfer');return a.predicates>=2*b.predicates&&a.targetMs>=2*(b.targetMs+b.sourceMs)})?'PASS':'NO_GO_SCALE'}}
if(require.main===module)fs.writeFileSync('fuckit_v012a_report.json',JSON.stringify(run(),null,2));module.exports={run};
