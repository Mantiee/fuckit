"use strict";
function runV26(files){
const start=Date.now(),names=Object.keys(files),arms=["live","static_lazy","eager","scratch_cone","scratch_full"],regimes=["sparse_all","sparse_one","dense_one","burst"];
const fail=m=>{throw Error(m)};
function rng(s){return ()=>{s=(s+0x6D2B79F5)|0;let t=Math.imul(s^s>>>15,1|s);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296}}
function parse(src){
 let ins=[],outs=[],g=new Map();
 for(let s of src.replace(/\/\/[^\n]*/g,"").split(";").map(s=>s.trim()).filter(Boolean)){
  if(/^(module|wire)\b/.test(s)||s==="endmodule")continue;
  if(/^(input|output)\b/.test(s)){let [_,type,body]=s.match(/^(input|output)\s+([\s\S]+)$/);(type==="input"?ins:outs).push(...body.split(",").map(x=>x.trim()));continue;}
  let m=s.match(/^(and|nand|or|nor|xor|xnor|not|buf)\s+\w+\s*\(([\s\S]+)\)$/);if(!m)fail("unknown "+s);
  let [o,...args]=m[2].split(",").map(x=>x.trim());if(g.has(o)||ins.includes(o)||!args.length||(["not","buf"].includes(m[1])&&args.length!==1))fail("bad gate "+s);g.set(o,{op:m[1],args});
 }
 let idx=new Map(ins.map((x,i)=>[x,i])),vis=new Set(),nodes=ins.map(()=>null);
 function dfs(x){if(idx.has(x))return idx.get(x);if(vis.has(x)||!g.has(x))fail("cycle or undefined "+x);vis.add(x);let z=g.get(x),args=z.args.map(dfs);vis.delete(x);let i=nodes.length;nodes.push({op:z.op,args});idx.set(x,i);return i}
 for(let x of g.keys())dfs(x);let output=outs.map(dfs),fan=nodes.map(()=>[]);for(let i=ins.length;i<nodes.length;i++)for(let j of new Set(nodes[i].args))fan[j].push(i);
 return {nodes,fan,output,nin:ins.length};
}
function evaluate(n,read,short){let a=n.args,op=n.op,v=0;
 if(op==="not")return 1^read(a[0]);if(op==="buf")return read(a[0]);
 if(op==="and"||op==="nand"){v=1;for(let j of a){v&=read(j);if(short&&!v)break;}return op==="nand"?1^v:v;}
 if(op==="or"||op==="nor"){for(let j of a){v|=read(j);if(short&&v)break;}return op==="nor"?1^v:v;}
 for(let j of a)v^=read(j);return op==="xnor"?1^v:v;
}
function stream(c,seed,regime){let r=rng(seed),initial=Array.from({length:c.nin},()=>r()<.5?0:1),events=[];
 for(let t=0;t<128;t++){let flips=[];if(regime==="dense_one"){for(let i=0;i<c.nin;i++)if(r()<.5)flips.push(i)}else flips=[Math.floor(r()*c.nin)];
 let q=regime==="sparse_all"||regime==="burst"&&t%16===15?c.output:regime==="burst"?[]:[c.output[Math.floor(r()*c.output.length)]];events.push({flips,q});}return {initial,events}}
function simulate(c,s,arm){
 const t0=Date.now(),{nodes,fan,nin}=c,L=nodes.length,values=new Uint8Array(L),valid=new Uint8Array(L),pending=new Uint8Array(L);
 values.set(s.initial);valid.fill(1,0,nin);
 const active=arm==="live"?nodes.map(()=>new Set()):null,deps=arm==="live"?nodes.map(()=>[]):null;
 let ct={gates:0,reads:0,edges:0,links:0,bits:0,queries:0,peakCached:0},cached=0,answer=[],heap=[];
 function calc(i,read,short=true){ct.gates++;return evaluate(nodes[i],j=>{ct.reads++;return read(j)},short)}
 function push(x){if(pending[x])return;pending[x]=1;let i=heap.length;heap.push(x);while(i){let p=(i-1)>>1;if(heap[p]<=x)break;heap[i]=heap[p];i=p}heap[i]=x}
 function pop(){let r=heap[0],x=heap.pop();if(heap.length){let i=0;while(i*2+1<heap.length){let j=i*2+1;if(j+1<heap.length&&heap[j+1]<heap[j])j++;if(heap[j]>=x)break;heap[i]=heap[j];i=j}heap[i]=x}pending[r]=0;return r}
 function pull(i){if(valid[i])return values[i];let d=[];let v=calc(i,j=>{if(active)d.push(j);return pull(j)},arm!=="static_lazy");if(active){let newd=[...new Set(d)];for(let j of deps[i])if(!newd.includes(j)){active[j].delete(i);ct.links++}for(let j of newd)if(!deps[i].includes(j)){active[j].add(i);ct.links++}deps[i]=newd;}
 values[i]=v;valid[i]=1;cached++;ct.peakCached=Math.max(ct.peakCached,cached);return v}
 function invalidate(flips){let stack=flips.slice();while(stack.length){let i=stack.pop();for(let j of active?active[i]:fan[i]){ct.edges++;if(valid[j]){valid[j]=0;cached--;stack.push(j)}}}}
 if(arm==="eager"){for(let i=nin;i<L;i++)values[i]=calc(i,j=>values[j]);ct.peakCached=L-nin}
 for(let {flips,q} of s.events){
 for(let i of flips)values[i]^=1;
 if(arm==="live"||arm==="static_lazy")invalidate(flips);
 if(arm==="eager"){for(let i of flips)for(let j of fan[i]){ct.edges++;push(j)}
 while(heap.length){let i=pop(),v=calc(i,j=>values[j]);if(v!==values[i]){values[i]=v;for(let j of fan[i]){ct.edges++;push(j)}}}}
 if(!q.length)continue;ct.queries++;ct.bits+=q.length;
 if(arm==="scratch_full"){for(let i=nin;i<L;i++)values[i]=calc(i,j=>values[j]);ct.peakCached=L-nin}
 if(arm==="scratch_cone"){valid.fill(0,nin);cached=0;}
 let a=q.map(i=>(arm==="live"||arm==="static_lazy"||arm==="scratch_cone")?pull(i):values[i]).join("");answer.push(a)
 }
 let hash=2166136261;for(let a of answer){for(let i=0;i<a.length;i++)hash=Math.imul(hash^a.charCodeAt(i),16777619)>>>0;hash=Math.imul(hash^255,16777619)>>>0;}
 return {ct,ms:Date.now()-t0,answer,hash};
}
let toy=parse("module test(a,b,c,y); input a,b,c; output y; wire x; and g1(x,a,b); xor g2(y,x,c); endmodule");
let init={initial:[0,0,0],events:[]};let prev=0;for(let k=0;k<8;k++){let flips=[];for(let i=0;i<3;i++)if(((prev^k)>>i)&1)flips.push(i);init.events.push({flips,q:toy.output});prev=k}
let expected=Array.from({length:8},(_,k)=>String(((k&1)&((k>>1)&1))^((k>>2)&1))).join("");for(let a of arms)if(simulate(toy,init,a).answer.join("")!==expected)fail("toy "+a);
let records=[],parseMs=0,genMs=0,verifyMs=0,circuits={};
for(let name of names){let t=Date.now(),c=parse(files[name]);parseMs+=Date.now()-t;circuits[name]={inputs:c.nin,outputs:c.output.length,gates:c.nodes.length-c.nin};
for(let regime of regimes)for(let seed=26001;seed<=26008;seed++){
t=Date.now();let s=stream(c,seed,regime);genMs+=Date.now()-t;let results={},order=arms.slice(seed%arms.length).concat(arms.slice(0,seed%arms.length));for(let a of order)results[a]=simulate(c,s,a);
t=Date.now();let ref=JSON.stringify(results.scratch_full.answer);for(let a of arms){if(JSON.stringify(results[a].answer)!==ref)fail("parity "+name+" "+seed+" "+regime+" "+a);delete results[a].answer}verifyMs+=Date.now()-t;records.push({name,regime,seed,results});
}}
let summary={};for(let regime of regimes){let rows=records.filter(x=>x.regime===regime);summary[regime]={};for(let a of arms){let sum={ms:0,gates:0,reads:0,edges:0,links:0,bits:0,queries:0};for(let row of rows){let z=row.results[a];sum.ms+=z.ms;for(let k of Object.keys(sum))if(k!=="ms")sum[k]+=z.ct[k]}summary[regime][a]=sum}}
return {circuits,regimes,arms,selftest:"pass",parity:records.length*arms.length,parseMs,genMs,verifyMs,wallMs:Date.now()-start,summary,records};
}
const hashes={"c432":"c886d1ca96acbfea3d04ede8636a5ad0aafde796","c880":"1c40743fc6332319823354b3bdd4f622dad8345f","c1355":"48c078ce3c71be075a432ba4ba05d10aaa9430af","c1908":"54f07d0135ae63be28983e5085279b66e4dd354e","c6288":"c42d4b527db95026e54ec417020c8deefd07a812"};
(async()=>{const fs=require("node:fs"),crypto=require("node:crypto"),files={};for(const [name,sha] of Object.entries(hashes)){const r=await fetch("https://raw.githubusercontent.com/jpsety/verilog_benchmark_circuits/b4c6b6203b95b5314d47365f4a8196c08145519b/"+name+".v");if(!r.ok)throw Error("download "+name);const b=Buffer.from(await r.arrayBuffer());if(crypto.createHash("sha1").update("blob "+b.length+"\0").update(b).digest("hex")!==sha)throw Error("hash mismatch "+name);files[name]=b.toString("utf8");}const report=runV26(files);fs.writeFileSync(process.argv[2]||"v026_report.json",JSON.stringify(report));console.log(JSON.stringify({wallMs:report.wallMs,parity:report.parity,summary:report.summary}));})().catch(e=>{console.error(e);process.exitCode=1});
