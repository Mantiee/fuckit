// v0.23a: adaptive history and contradiction-directed acquisition. Node >=18.
const {performance}=require('node:perf_hooks');
const SOURCES={"shuttle.95":"06467e263b5b0aae0ddf6d10ee30a446d8f4a0d3","cheese.95":"ed98382fbe112754408046bcf4244c55418b138f","4x3.95":"4eaf0ca7a4f820b9494e58547cec192fd9236467"};
const SEEDS=[2301,2302,2303],ARMS=["fixed1","fixed3","fixed5","adaptive_count","adaptive_random","candidate"],CHECK=[256,1024,2048,4096];
const D=5,MIN=8;
function rng(seed){let s=seed>>>0;return ()=>{s=(s+0x6D2B79F5)>>>0;let t=s;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296}}
function pick(p,r){let q=r(),s=0;for(let i=0;i<p.length;i++){s+=p[i];if(q<s||i===p.length-1)return i}}
function parse(raw){
 const l=raw.split(/\r?\n/).map(x=>x.split('#')[0].trim()).filter(Boolean),header={};let p=0;
 while(p<l.length&&!/^(T|O|R)\s*:/.test(l[p])){let [k,...rest]=l[p++].split(':');let v=rest.join(':').trim();if(k==='start'&&!v)v=l[p++];header[k.trim()]=v}
 let names=x=>/^\d+$/.test(x)?Array.from({length:+x},(_,i)=>String(i)):x.split(/\s+/),S=names(header.states),A=names(header.actions),O=names(header.observations),n=S.length,m=A.length,k=O.length;
 let T=Array.from({length:m},()=>Array.from({length:n},()=>Array(n).fill(0))),Z=Array.from({length:m},()=>Array.from({length:n},()=>Array(k).fill(0))),R=Array.from({length:m},()=>Array.from({length:n},()=>Array.from({length:n},()=>Array(k).fill(0))));
 const inds=(x,ns)=>{if(x==='*')return ns.map((_,i)=>i);let i=ns.indexOf(x);if(i<0)throw Error('unknown '+x);return [i]};
 while(p<l.length){let s=l[p++],parts=s.split(':').map(x=>x.trim()),type=parts[0];
  if(type==='T'||type==='O'){if(parts.length!==2)throw Error('unsupported matrix syntax '+s);let aa=inds(parts[1],A),cols=type==='T'?n:k,mat=[];for(let i=0;i<n;i++){let a=l[p++].split(/\s+/).map(Number);if(a.length!==cols)throw Error('shape');mat.push(a)}for(let a of aa)(type==='T'?T:Z)[a]=mat.map(x=>x.slice())}
  else if(type==='R'){if(parts.length!==5)throw Error('reward syntax '+s);let [ob,val]=parts[4].split(/\s+/);for(let a of inds(parts[1],A))for(let i of inds(parts[2],S))for(let j of inds(parts[3],S))for(let o of inds(ob,O))R[a][i][j][o]=+val}
  else throw Error(s)
 }
 let start=header.start.split(/\s+/).map(Number);
 for(let a of [start,...T.flat(),...Z.flat()])if(a.some(x=>!Number.isFinite(x)||x<0)||Math.abs(a.reduce((s,x)=>s+x,0)-1)>1e-5)throw Error('probability row');
 if(start.length!==n)throw Error('start shape');
 return {n,m,k,T,Z,R,start,gamma:+header.discount}
}
function env(model,seed){let r=rng(seed),s;return {reset(){s=pick(model.start,r);return ['-1:0']},step(a){let old=s;s=pick(model.T[a][s],r);let o=pick(model.Z[a][s],r),reward=model.R[a][old][s][o];return {o,reward}}}}
function next(h,a,o,r){return [o+':'+r,a+'@'+h[0],...h.slice(1,D-1)]}
function obs(h){return +h[0].split(':')[0]}
function out(o,r){return o+':'+r}
function node(depth,m,parent=null){return {depth,parent,children:new Map(),rows:[],counts:Array.from({length:m},()=>new Map()),ns:new Int32Array(m),id:-1,split:false,conflict:new Float64Array(m)}}
function insert(root,rec,m){let n=root;for(let d=0;d<=rec.h.length;d++){n.rows.push(rec);n.ns[rec.a]++;let q=n.counts[rec.a];q.set(rec.y,(q.get(rec.y)||0)+1);if(d===rec.h.length)break;let token=rec.h[d];if(!n.children.has(token))n.children.set(token,node(d+1,m,n));n=n.children.get(token)}}
function ll(count,n){let s=0;if(n)for(let v of count.values())s+=v*Math.log(v/n);return s}
function splitScore(n,m){let children=[...n.children.values()].filter(c=>c.rows.length>=MIN);if(children.length<2)return -Infinity;let gain=0,df=0;
 for(let a=0;a<m;a++){let eligible=children.filter(c=>c.ns[a]>=4);if(eligible.length<2)continue;let pool=new Map(),cnt=0,sum=0;for(let c of eligible){cnt+=c.ns[a];sum+=ll(c.counts[a],c.ns[a]);for(let [k,v] of c.counts[a])pool.set(k,(pool.get(k)||0)+v)}
  gain+=sum-ll(pool,cnt);df+=(eligible.length-1)*Math.max(1,pool.size-1);
 }
 return gain-.5*df*Math.log(Math.max(2,n.rows.length))-2;
}
function conflict(n,m){for(let a=0;a<m;a++){let best=0;if(n.ns[a]<8)continue;for(let c of n.children.values()){let z=c.ns[a];if(z<4||z===n.ns[a])continue;let tv=0;for(let [k,v] of n.counts[a])tv+=Math.abs((c.counts[a].get(k)||0)/z-v/n.ns[a]);best=Math.max(best,.5*tv*z/(z+8)/Math.sqrt(1+z/8))}n.conflict[a]=best}}
function build(records,m,k,arm){
 const root=node(0,m);for(let r of records)insert(root,r,m);
 let states=[],splits=0,adaptive=arm.startsWith('adaptive')||arm==='candidate',cap=adaptive?D:+arm.slice(5);
 function visit(n){n.id=states.length;states.push(n);conflict(n,m);if(n.depth>=cap)return;
 let cs=[...n.children.values()].filter(c=>c.rows.length>=MIN);if(n.depth===0||(!adaptive&&cs.length)|| (adaptive&&splitScore(n,m)>0)){n.split=true;if(n.depth>0)splits++;for(let c of cs)visit(c)}}
 visit(root);
 function resolve(h){let n=root;for(let token of h){if(!n.split)break;let c=n.children.get(token);if(!c||c.id<0)break;n=c}return n}
 // Parent/fallback counts are retained; transition estimates use the same raw records.
 let edges=states.map(n=>Array.from({length:m},()=>new Map()));
 for(let n of states){for(let r of n.rows){let dst=resolve(r.next).id,q=edges[n.id][r.a],key=dst+'|'+r.y;let e=q.get(key);if(!e)q.set(key,{dst,o:r.o,r:r.r,c:1});else e.c++}}
 const trans=states.map(n=>Array.from({length:m},(_,a)=>{let b=n;while(b.parent&&b.ns[a]<4)b=b.parent;let v=[...edges[b.id][a].values()];return v.map(e=>({...e,p:e.c/Math.max(1,b.ns[a])}))}));
 const counts=states.map(n=>Array.from(n.ns));
 let depths=Array(D+1).fill(0);for(let n of states)depths[n.depth]++;
 return {root,states,resolve,trans,counts,splits,depths,m,k}
}
function plan(M,mode,target=-1,horizon=12){let n=M.states.length,m=M.m,V=new Float64Array(n),Q=Array.from({length:n},()=>new Float64Array(m));
 for(let it=0;it<horizon;it++){let W=new Float64Array(n);for(let i=0;i<n;i++){let best=-Infinity;for(let a=0;a<m;a++){let q=0,edges=M.trans[i][a];if(mode==='count'||mode==='candidate'){q=1/Math.sqrt(1+M.counts[i][a]);if(mode==='candidate')q+=2*M.states[i].conflict[a];for(let e of edges)q+=.95*e.p*V[e.dst]}
 else if(mode==='goal'){for(let e of edges)q+=e.p*(e.o===target?1:.95*V[e.dst])}
 else{for(let e of edges)q+=e.p*(e.r+.95*V[e.dst])}
 Q[i][a]=q;best=Math.max(best,q)}W[i]=best}V=W}
 return Q
}
function choose(Q,id,r,extra=null){let a=Q[id],best=-Infinity,ids=[];for(let i=0;i<a.length;i++){let v=a[i]+(extra?extra(i):0);if(v>best+1e-10){best=v;ids=[i]}else if(Math.abs(v-best)<=1e-10)ids.push(i)}return ids[Math.floor(r()*ids.length)]}
function trace(model,seed,N=512){let E=env(model,seed),r=rng(seed+987),h=E.reset(),rows=[];for(let t=0;t<N;t++){if(t%64===0)h=E.reset();let a=Math.floor(r()*model.m),v=E.step(a),z=next(h,a,v.o,v.reward);rows.push({h,a,o:v.o,r:v.reward,y:out(v.o,v.reward),next:z});h=z}return rows}
function predict(M,rows){let correct=0,nll=0;for(let r of rows){let n=M.resolve(r.h),p=new Float64Array(M.k).fill(.5);for(let e of M.trans[n.id][r.a])p[e.o]+=Math.max(1,n.ns[r.a])*e.p;let sum=p.reduce((a,b)=>a+b,0),b=0;for(let i=1;i<p.length;i++)if(p[i]>p[b])b=i;correct+=+(b===r.o);nll-=Math.log(p[r.o]/sum)}return {correct,n:rows.length,nll}}
function evaluate(M,model,seed){
 let ret=0,undiscounted=0,steps=0,goals=[],Q=plan(M,'reward',-1,16),rewardEpisodes=[];
 for(let e=0;e<20;e++){let E=env(model,seed+100*e),r=rng(seed+100*e+3),h=E.reset(),z=0,u=0;for(let t=0;t<40;t++){let a=choose(Q,M.resolve(h).id,r),v=E.step(a);z+=model.gamma**t*v.reward;u+=v.reward;steps++;h=next(h,a,v.o,v.reward)}ret+=z;undiscounted+=u;rewardEpisodes.push(z)}
 for(let o=0;o<model.k;o++){let Q=plan(M,'goal',o,16),hit=0,used=0,episodes=[];for(let e=0;e<8;e++){let E=env(model,seed+10000+o*1000+e*100),r=rng(seed+10003+o*1000+e*100),h=E.reset(),success=false,t=0;for(;t<25;t++){let a=choose(Q,M.resolve(h).id,r),v=E.step(a);steps++;if(v.o===o){hit++;success=true;used+=t+1;break}h=next(h,a,v.o,v.reward)}episodes.push(success?t+1:0)}goals.push({o,hit,n:8,successfulSteps:used,episodes})}
 return {returnSum:ret,rewardSum:undiscounted,rewardEpisodes,goals,steps,goalHits:goals.reduce((a,b)=>a+b.hit,0),goalN:goals.length*8}
}
function runArm(model,seed,arm,held){let t0=performance.now(),E=env(model,seed),r=rng(seed+12345),h=E.reset(),records=[],M=null,Q=null,rebuildMs=0,acquireMs=0,checkpoints=[],actions=Array(model.m).fill(0),last=performance.now(),visits=new Map(),predMs=0;
 for(let i=0;i<4096;i++){
  if(i%64===0)h=E.reset();
  if(i%256===0){let t=performance.now();M=build(records,model.m,model.k,arm);Q=plan(M,arm==='candidate'?'candidate':'count',-1,8);visits=new Map();rebuildMs+=performance.now()-t}
  let t=performance.now(),id=M.resolve(h).id,random=arm==='adaptive_random'||r()<.1,a=random?Math.floor(r()*model.m):choose(Q,id,r,j=>.5/Math.sqrt(1+(visits.get(id*model.m+j)||0)));
  let v=E.step(a),z=next(h,a,v.o,v.reward);records.push({h,a,o:v.o,r:v.reward,y:out(v.o,v.reward),next:z});h=z;actions[a]++;let key=id*model.m+a;visits.set(key,(visits.get(key)||0)+1);acquireMs+=performance.now()-t;
  if(CHECK.includes(i+1)){t=performance.now();let B=build(records,model.m,model.k,arm);rebuildMs+=performance.now()-t;t=performance.now();let p=predict(B,held);predMs+=performance.now()-t;checkpoints.push({steps:i+1,states:B.states.length,splits:B.splits,depths:B.depths,prediction:p,elapsedMs:performance.now()-t0});if(i+1===4096)M=B}
  if(performance.now()-last>=5000){console.log(JSON.stringify({arm,seed,step:i+1,total:4096,elapsedMs:performance.now()-t0,etaMs:(performance.now()-t0)*(4095-i)/(i+1)}));last=performance.now()}
 }
 let t=performance.now(),evaluation=evaluate(M,model,seed+200000),evalMs=performance.now()-t;
 return {arm,seed,checkpoints,actions,evaluation,rebuildMs,acquireMs,predMs,evalMs,wallMs:performance.now()-t0}
}
function selftest(){
 let m={n:1,m:1,k:1,T:[[[1]]],Z:[[[1]]],R:[[[[2]]]],start:[1],gamma:.95},E=env(m,1);E.reset();if(E.step(0).reward!==2)throw Error('sim');
 let rows=trace(m,1,64),M=build(rows,1,1,'fixed3');if(predict(M,rows).correct!==64||evaluate(M,m,5).goalHits!==8)throw Error('model');
 // Hand fixture: same present observation, two distinguishable past actions.
 let rs=[];for(let i=0;i<80;i++){let h=['0:0',i%2+'@0:0'];rs.push({h,a:0,o:i%2,r:0,y:out(i%2,0),next:next(h,0,i%2,0)})}
 let B=build(rs,1,2,'candidate');if(B.splits<1||B.resolve(rs[0].h).id===B.resolve(rs[1].h).id)throw Error('split test')
}
function run(name,raw){selftest();let t=performance.now(),model=parse(raw),rows=[],order=[];for(let seed of SEEDS){let held=trace(model,seed+100000);let off=seed%ARMS.length;for(let arm of [...ARMS.slice(off),...ARMS.slice(0,off)]){let z=runArm(model,seed,arm,held);rows.push(z);order.push([seed,arm]);console.log(JSON.stringify({game:name,seed,arm,states:z.checkpoints[3].states,splits:z.checkpoints[3].splits,goal:z.evaluation.goalHits+'/'+z.evaluation.goalN,reward:z.evaluation.returnSum/20,ms:z.wallMs,done:rows.length,total:18,elapsedMs:performance.now()-t}))}}return {name,shape:{states:model.n,actions:model.m,observations:model.k},rows,order,wallMs:performance.now()-t,heldoutTransitions:SEEDS.length*512}}
async function main(){let result=[];for(let [name,sha] of Object.entries(SOURCES)){let r=await fetch('https://raw.githubusercontent.com/cassandra/pomdp-solve/master/examples/pomdp-files/'+name+'.POMDP');if(!r.ok)throw Error(r.status);let b=Buffer.from(await r.arrayBuffer()),h=require('node:crypto').createHash('sha1').update('blob '+b.length+'\0').update(b).digest('hex');if(h!==sha)throw Error('changed input');result.push(run(name,b.toString()))}require('node:fs').writeFileSync('v023a_report.json',JSON.stringify(result,null,2))}
if(require.main===module)main().catch(e=>{console.error(e);process.exitCode=1});
module.exports={run,selftest,parse,build,SOURCES};
