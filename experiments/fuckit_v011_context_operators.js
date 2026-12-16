"use strict";
function experiment(seed=301, arms=["base","context"]){
  const INF=1e9,S=4096,PAD=129,now=()=>Date.now(),start=now();
  const tasks=[
    ["sum-plus","sum","plus"],["sum-cover","sum","cover"],
    ["sqrsum-plus","square","plus"],["sqrsum-cover","square","cover"],
    ["min-neg","min","neg"],["mts-neg","suffix","neg"],
    ["mts-cover","suffix","cover"],["mss-neg","subarray","neg"],
    ["second_min-neg","second","neg"],["third_min-neg","third","neg"],
    ["max1s-cover","ones","cover"]
  ];
  function rng(s){let x=s>>>0;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)%n}}
  function oracle(kind,x){
    if(kind==="sum")return x.reduce((s,v)=>s+v,0);
    if(kind==="square")return x.reduce((s,v)=>s+v*v,0);
    if(kind==="min")return x.reduce((s,v)=>Math.min(s,v),INF);
    if(kind==="second"||kind==="third"){let k=kind==="second"?1:2;return x.slice().sort((a,b)=>a-b)[k]??INF}
    if(kind==="suffix"){let m=-INF;for(const v of x)m=Math.max(0,m)+v;return m}
    if(kind==="subarray"){let m=0,b=0;for(const v of x){m=Math.max(0,m+v);b=Math.max(b,m)}return b}
    if(kind==="ones"){let m=0,b=0;for(const v of x){m=v===1?m+1:0;b=Math.max(b,m)}return b}
    throw Error("unknown oracle")
  }
  const apply=(op,x,a)=>x.map(v=>op==="plus"?v+a:op==="cover"?a:-v);
  function samples(seed,binary,op,count,maxlen,mag){
    const r=rng(seed),list=()=>{let n=1+r(maxlen),mode=r(6),v=binary?r(2):r(2*mag+1)-mag;return Array.from({length:n},()=>mode===0?v:mode===1?0:binary?r(2):r(2*mag+1)-mag)};
    return Array.from({length:count},()=>{let l=list(),r0=list(),a=op==="neg"?1:binary?r(2):r(7)-3;return{l,r:r0,a,m:l.concat(r0),u:apply(op,l,a)}})
  }
  function makeBank(Q,binary,context){
    const bank=[{name:"Q(x)",f:Q},{name:"length(x)",f:x=>x.length}];
    if(!context)return bank;
    const add=(name,f)=>bank.push({name,f});
    const transformed=(name,g,base)=>{let b=base===undefined?0:Q(base);add(name,x=>Q(g(x))-b)};
    if(binary){
      const p=Array(PAD).fill(1);
      transformed("Q(ones++x)-Q(ones)",x=>p.concat(x),p);
      transformed("Q(x++ones)-Q(ones)",x=>x.concat(p),p);
      return bank
    }
    const neg=x=>x.map(v=>-v);
    transformed("Q(-x)",neg);
    transformed("Q(x+1)",x=>x.map(v=>v+1));
    transformed("Q(x+2)",x=>x.map(v=>v+2));
    add("Q(x+1)-Q(x)",x=>Q(x.map(v=>v+1))-Q(x));
    add("Q(x+2)-2Q(x+1)+Q(x)",x=>Q(x.map(v=>v+2))-2*Q(x.map(v=>v+1))+Q(x));
    for(let sign of [1,-1]){
      const g=x=>sign===1?x:neg(x),label=sign===1?"x":"-x";
      transformed(`Q(S++${label})-Q(S)`,x=>[S,...g(x)],[S]);
      transformed(`Q(${label}++S)-Q(S)`,x=>[...g(x),S],[S]);
      transformed(`Q(S++${label}++S)-Q(S,S)`,x=>[S,...g(x),S],[S,S]);
      transformed(`Q(-S++${label})`,x=>[-S,...g(x)]);
      transformed(`Q(-S,-S++${label})`,x=>[-S,-S,...g(x)]);
    }
    return bank
  }
  const same=(a,b)=>a.length===b.length&&a.every((v,i)=>v===b[i]);
  const sig=v=>Array.from(v.slice(0,8)).join(",");
  const atom=(code,dep,fn,envs)=>({code,dep,fn,v:Float64Array.from(envs,fn)});
  function buildPool(envs,allowed,d,update,op,deadline,counters){
    const atoms=[];
    function add(code,dep,fn){let a=atom(code,dep,fn,envs);if(a.v.every(Number.isSafeInteger))atoms.push(a)}
    add("0",0,()=>0);add("1",0,()=>1);add("-1",0,()=>-1);
    for(const j of allowed){
      add(`${update?"s":"l"}[${j}]`,1<<j,e=>e[j]);
      if(!update)add(`r[${j}]`,1<<j,e=>e[d+j]);
    }
    const direct=atoms.slice();
    for(const a of direct.slice(3))add(`-(${a.code})`,a.dep,e=>-a.fn(e));
    if(update&&op!=="neg"){
      const a=e=>e[d];
      add("a",0,a);add("a*a",0,e=>a(e)**2);
      add("a*(a-1)/2",0,e=>a(e)*(a(e)-1)/2);
      for(const j of allowed){
        add(`a*s[${j}]`,1<<j,e=>a(e)*e[j]);
        add(`a*a*s[${j}]`,1<<j,e=>a(e)**2*e[j]);
        add(`a*(a-1)/2*s[${j}]`,1<<j,e=>a(e)*(a(e)-1)/2*e[j]);
        add(`-a*s[${j}]`,1<<j,e=>-a(e)*e[j]);
      }
    }
    const pool=[],map=new Map();
    function insert(x){
      if(!x.v.every(Number.isSafeInteger))return;
      const k=sig(x.v),bucket=map.get(k)||[];
      if(bucket.some(y=>same(y.v,x.v)))return;
      bucket.push(x);map.set(k,bucket);pool.push(x);
    }
    for(const a of atoms)insert(a);
    const ops=[["+",(x,y)=>x+y],["min",Math.min],["max",Math.max]];
    // Pair sums of tag-polynomial terms, min/max of all atoms, with observational deduplication.
    for(let i=0;i<atoms.length;i++){
      if(now()>deadline)throw Error("budget");
      for(let j=i;j<atoms.length;j++)for(const [name,fn] of ops){
        const a=atoms[i],b=atoms[j],v=Float64Array.from(a.v,(x,k)=>fn(x,b.v[k]));
        insert({code:name==="+"?`(${a.code}+${b.code})`:`${name}(${a.code},${b.code})`,dep:a.dep|b.dep,fn:e=>fn(a.fn(e),b.fn(e)),v});
        counters.generated++;
      }
    }
    return{pool,map,atoms}
  }
  function synth(y,lib,deadline,update){
    const {pool,map,atoms}=lib,hit=v=>(map.get(sig(v))||[]).find(e=>same(e.v,v));
    let h=hit(y);if(h)return h;
    if(update){
      for(const a of atoms){
        let diff=Float64Array.from(y,(v,k)=>v-a.v[k]),b=hit(diff);
        if(b)return{code:`(${a.code}+${b.code})`,dep:a.dep|b.dep,fn:e=>a.fn(e)+b.fn(e)}
      }
    }
    for(const max of [true,false]){
      const eligible=[];
      for(let z=0;z<pool.length;z++){
        if((z&255)===0&&now()>deadline)throw Error("budget");
        const a=pool[z],eq=[];let ok=true;
        for(let i=0;i<y.length;i++){
          if(max?a.v[i]>y[i]:a.v[i]<y[i]){ok=false;break}
          if(a.v[i]===y[i])eq.push(i)
        }
        if(ok&&eq.length)eligible.push({a,eq})
      }
      const covered=new Uint8Array(y.length),terms=[];let missing=y.length;
      while(missing&&terms.length<5){
        let best=null,score=0;
        for(const z of eligible){let s=0;for(let i of z.eq)if(!covered[i])s++;if(s>score){score=s;best=z}}
        if(!best)break;
        terms.push(best.a);for(let i of best.eq)if(!covered[i]){covered[i]=1;missing--}
      }
      if(!missing)return{code:`${max?"max":"min"}(${terms.map(t=>t.code).join(",")})`,dep:terms.reduce((s,t)=>s|t.dep,0),fn:e=>(max?Math.max:Math.min)(...terms.map(t=>t.fn(e)))}
    }
    return null
  }
  function learn(kind,op,binary,context,train,guard,budget){
    const t=now(),deadline=t+budget,counters={calls:0,items:0,generated:0,rounds:0};
    const Q=x=>{counters.calls++;counters.items+=x.length;return oracle(kind,x)},bank=makeBank(Q,binary,context),d=bank.length;
    const vector=x=>bank.map(f=>f.f(x));
    const data=train.map(e=>({l:vector(e.l),r:vector(e.r),m:vector(e.m),u:vector(e.u),a:e.a}));
    const columns=bank.map((_,j)=>data.flatMap(e=>[e.l[j],e.r[j],e.m[j],e.u[j]]));
    let allowed=[];for(let j=0;j<d;j++)if(!allowed.some(k=>same(columns[k],columns[j])))allowed.push(j);
    const initial=allowed.map(j=>bank[j].name);
    let merge,update;
    try{
      while(allowed.includes(0)&&allowed.length&&counters.rounds<d){
        if(now()>deadline)throw Error("budget");
        counters.rounds++;
        const L=buildPool(data.map(e=>e.l.concat(e.r)),allowed,d,false,op,deadline,counters);
        const U=buildPool(data.map(e=>e.l.concat(e.a)),allowed,d,true,op,deadline,counters);
        merge=Array(d).fill(null);update=Array(d).fill(null);
        for(const j of allowed){merge[j]=synth(Float64Array.from(data,e=>e.m[j]),L,deadline,false);update[j]=synth(Float64Array.from(data,e=>e.u[j]),U,deadline,true)}
        const good=allowed.filter(j=>merge[j]&&update[j]);
        if(good.length===allowed.length)break;
        allowed=good;
      }
    }catch(e){if(e.message!=="budget")throw e;return{status:"budget",fit_ms:now()-t,initial_features:initial,counters}}
    if(!allowed.includes(0)||!merge?.[0]||!update?.[0]||!allowed.every(j=>merge[j]&&update[j]))return{status:"no_closed_rules",fit_ms:now()-t,initial_features:initial,counters};
    let needed=1,prev=0;
    while(prev!==needed){prev=needed;for(const j of allowed)if(needed&(1<<j))needed|=merge[j].dep|update[j].dep}
    const use=allowed.filter(j=>needed&(1<<j));
    if(use.some(j=>!merge[j]||!update[j]))throw Error("broken closure");
    const enc=x=>{let v=Array(d).fill(0);for(const j of use)v[j]=bank[j].f(x);return v};
    const combine=(l,r)=>{const e=l.concat(r),v=Array(d).fill(0);for(const j of use)v[j]=merge[j].fn(e);return v};
    const upd=(s,a)=>{const e=s.concat(a),v=Array(d).fill(0);for(const j of use)v[j]=update[j].fn(e);return v};
    const fit_ms=now()-t,fit_calls=counters.calls,fit_items=counters.items,gt=now();let checks=0,errors=0;
    for(const e of guard){
      const l=enc(e.l),r=enc(e.r),m=enc(e.m),u=enc(e.u);
      for(const j of use){checks+=2;if(combine(l,r)[j]!==m[j])errors++;if(upd(l,e.a)[j]!==u[j])errors++}
    }
    const result={status:errors?"guard_rejected":"accepted",fit_ms,guard_ms:now()-gt,guard_checks:checks,guard_errors:errors,fit_calls,fit_items,guard_calls:counters.calls-fit_calls,guard_items:counters.items-fit_items,counters,initial_features:initial,rules:use.map(j=>({j,feature:bank[j].name,merge:merge[j].code,update:update[j].code}))};
    if(!errors)Object.assign(result,{enc,combine,upd});
    return result
  }
  function evaluate(model,kind,op,binary,seed){
    const t=now(),r=rng(seed),report={queries:0,correct:0,updates:0,leaf_calls:0,leaf_items:0};
    if(model.status!=="accepted")return{...report,ms:0};
    for(const N of [32,64,128]){
      let vals=Array.from({length:N},()=>binary?r(2):r(11)-5),tree=Array(4*N),lazy=Array(4*N).fill(null);
      const tag=(old,a)=>old===null?a:op==="plus"?old+a:op==="cover"?a:old^1;
      function build(i,l,h){if(l===h){tree[i]=model.enc([vals[l]]);return}let m=(l+h)>>1;build(i*2,l,m);build(i*2+1,m+1,h);tree[i]=model.combine(tree[i*2],tree[i*2+1])}
      function use(i,a){if(op==="neg"&&a===0)return;tree[i]=model.upd(tree[i],a);lazy[i]=tag(lazy[i],a)}
      function push(i){if(lazy[i]!==null){use(i*2,lazy[i]);use(i*2+1,lazy[i]);lazy[i]=null}}
      function update(i,l,h,x,y,a){if(x<=l&&h<=y){use(i,a);return}push(i);let m=(l+h)>>1;if(x<=m)update(i*2,l,m,x,y,a);if(y>m)update(i*2+1,m+1,h,x,y,a);tree[i]=model.combine(tree[i*2],tree[i*2+1])}
      function query(i,l,h,x,y){if(x<=l&&h<=y)return tree[i];push(i);let m=(l+h)>>1,a=x<=m?query(i*2,l,m,x,y):null,b=y>m?query(i*2+1,m+1,h,x,y):null;return a&&b?model.combine(a,b):a||b}
      const c0=model.counters.calls,i0=model.counters.items;build(1,0,N-1);report.leaf_calls+=model.counters.calls-c0;report.leaf_items+=model.counters.items-i0;
      for(let k=0;k<128;k++){
        let x=r(N),y=r(N);if(x>y)[x,y]=[y,x];if(k%2===0){
          let a=op==="neg"?1:binary?r(2):r(7)-3;
          if(op==="plus"&&vals.slice(x,y+1).some(v=>Math.abs(v+a)>16))a=0;
          update(1,0,N-1,x,y,a);for(let j=x;j<=y;j++)vals[j]=apply(op,[vals[j]],a)[0];report.updates++
        }else{report.queries++;if(query(1,0,N-1,x,y)[0]===oracle(kind,vals.slice(x,y+1)))report.correct++}
      }
    }
    return{...report,ms:now()-t}
  }
  const rows=[];
  for(let ti=0;ti<tasks.length;ti++){
    const [task,kind,op]=tasks[ti],binary=kind==="ones",train=samples(seed*1009+ti*97,binary,op,96,16,5),guard=samples(seed*10007+ti*193,binary,op,64,64,10);
    for(const arm of arms){
      let m=learn(kind,op,binary,arm==="context",train,guard,arm==="context"?650:100);
      let evals=evaluate(m,kind,op,binary,seed*77003+ti*73);
      const {enc,combine,upd,...serial}=m;
      rows.push({task,seed,arm,...serial,eval:evals});
    }
  }
  return{seed,rows,wall_ms:now()-start,scope:"AutoLifter source-defined segment-tree semantics; black-box observations; bounded guards and held-out range execution, no formal CBMC or matched timing."}
}
if(typeof module!=="undefined"){module.exports=experiment;if(require.main===module){const report=[301,302,303].map(s=>experiment(s));require("fs").writeFileSync("fuckit_v011_report.json",JSON.stringify(report,null,2)+"\n");console.log(JSON.stringify(report,null,2));}}
