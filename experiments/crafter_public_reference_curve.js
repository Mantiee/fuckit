// Recompute the public Crafter reference curve from original episode logs.
// Node >=18, network required. No training, no local runtime measurement.
const fs=require("node:fs"),crypto=require("node:crypto");
const upstream="danijar/crafter",ref="e04542a2159f1aad3d4c5ad52e8185717380ee3a";
const paths={ppo:["scores/crafter_reward-ppo.json","0e349dabad587a7ea5e593f44cf114c83a6bf460"],dreamerv2:["scores/crafter_reward-dreamerv2.json","0466015f596c37dcad69850fcd42c682d88c6b68"],random:["scores/crafter_noreward-random.json","084ef46b745e694bab0f15fe83c129bb1b5b032f"]};
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const sd=a=>Math.sqrt(mean(a.map(x=>(x-mean(a))**2)));
async function main(){
 const out={};
 for(const [name,[path,sha]] of Object.entries(paths)){
  const r=await fetch("https://raw.githubusercontent.com/"+upstream+"/"+ref+"/"+path);
  if(!r.ok)throw Error("HTTP "+r.status+" "+path);
  const bytes=Buffer.from(await r.arrayBuffer());
  if(crypto.createHash("sha1").update("blob "+bytes.length+"\0").update(bytes).digest("hex")!==sha)throw Error("blob mismatch "+path);
  const a=JSON.parse(bytes.toString("utf8")),keys=Object.keys(a[0]).filter(k=>k.startsWith("achievement_")).sort();
  if(keys.length!==22)throw Error("achievement count");
  const runs=[...new Map(a.map(r=>[r.seed,r])).values()],curves=[];
  for(const budget of [32768,100000,250000,500000,1000000]){
   const rows=runs.map(r=>{
    const n=r.xs.filter(x=>x<=budget).length;
    if(!n||keys.some(k=>r[k].length!==r.xs.length))throw Error("bad episode log");
    const rates=keys.map(k=>100*r[k].slice(0,n).filter(x=>x>=1).length/n);
    return {seed:r.seed,episodes:n,last:r.xs[n-1],max:r.xs.at(-1),score:Math.exp(mean(rates.map(x=>Math.log1p(x))))-1,reward:mean(r.reward.slice(0,n)),rates};
   });
   curves.push({budget,mean:mean(rows.map(x=>x.score)),sd:sd(rows.map(x=>x.score)),min:Math.min(...rows.map(x=>x.score)),max:Math.max(...rows.map(x=>x.score)),n:rows.length,full:runs.filter(r=>r.xs.at(-1)>=budget-10000).length,rows});
  }
  out[name]={path,sha,rawRuns:a.length,seeds:runs.map(r=>({seed:r.seed,max:r.xs.at(-1)})),keys,curves};
  console.log(name,curves.map(({rows,...x})=>x));
 }
 fs.writeFileSync(process.argv[2]||"crafter_public_reference_curve.json",JSON.stringify({upstream,ref,formula:"episode end <= budget; mean seed geometric score with 1% offset; duplicate seed last as official",out}));
}
main().catch(e=>{console.error(e);process.exitCode=1;});
