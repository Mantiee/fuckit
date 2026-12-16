"""Fuckit v0.3: bounded GPU-only ecological qualification, not an AGI claim.
Four paired evolutionary arms: private/shared resources x no/yes public memory.
Public messages persist between generations; genomes do not inherit acquired weights.
Requires CUDA PyTorch. No downloads, network access, or external teacher.
"""
import argparse
import datetime as dt
import json
import time
from pathlib import Path

import torch

ARMS = ("private_no_board", "shared_no_board", "private_board", "shared_board")
A, G, N, K, H, M = 4, 4, 16, 4, 16, 4
# obs: previous action (8), food, probe value, probe valid, food fraction,
#      reserve, previous public message (4), board-valid flag, constant
D = 8 + 5 + M + 2
O = 2 * K + M + 1
STEPS = 48
BASE_COST = 0.18
RENEW = 0.32
CAP = 0.90
DEVICE = torch.device("cuda:0")


def generator(seed):
    g = torch.Generator(device=DEVICE)
    g.manual_seed(seed)
    return g


def rand(shape, g):
    return torch.rand(shape, device=DEVICE, generator=g)


def normal(shape, g):
    return torch.randn(shape, device=DEVICE, generator=g)


def perm(g):
    return rand((G, K), g).argsort(-1)


def values(p):
    return torch.tensor([0.22, 0.65, 1.08, 1.50], device=DEVICE)[p]


def init(g):
    # Paired initial populations across arms. Mask encodes developmental connectivity.
    shapes = {"wi": (D,H), "wr": (H,H), "wo": (H,O), "b": (H,),
              "alpha": (H,), "decay": (H,), "mask": (H,H), "nodes": (H,)}
    out = {}
    for key, shape in shapes.items():
        s = (1,G,N,*shape)
        if key == "mask": x = rand(s,g) < 0.35
        elif key == "nodes": x = rand(s,g) < 0.70
        elif key == "alpha": x = normal(s,g) * 0.2
        elif key == "decay": x = normal(s,g) * 0.3
        else: x = normal(s,g) * (0.45 if key == "b" else 0.4)
        out[key] = x.expand(A,*x.shape[1:]).clone()
    out["nodes"][...,0] = True
    return out


def active_mask(dna):
    n = dna["nodes"]
    return dna["mask"] & n.unsqueeze(-1) & n.unsqueeze(-2)


def sync():
    torch.cuda.synchronize()


def evolve(dna, score, g):
    # Four-way tournament selection, one unmutated elite per arm; asexual reproduction.
    # Scores are end-of-life energy, not benchmark answers.
    flat = score.reshape(A,G*N)
    choices = torch.randint(G*N,(A,G*N,4),device=DEVICE,generator=g)
    v = flat.gather(1,choices.reshape(A,-1)).reshape(A,G*N,4)
    parent = choices.gather(-1,v.argmax(-1,keepdim=True)).squeeze(-1)
    parent[:,0] = flat.argmax(-1)
    arm = torch.arange(A,device=DEVICE)[:,None]
    result = {}
    for key,x in dna.items():
        shape = x.shape[3:]
        old = x.reshape(A,G*N,*shape)[arm,parent].reshape_as(x)
        if x.dtype == torch.bool:
            rate = 0.025 if key == "mask" else 0.04
            new = old ^ (rand(old.shape,g) < rate)
        else:
            new = (old + normal(old.shape,g)*0.10*(rand(old.shape,g)<0.20)).clamp(-3,3)
        new[:,0,0] = old[:,0,0]
        result[key] = new
    result["nodes"][...,0] = True
    return result


def empty_board():
    return (torch.zeros(A,G,M,device=DEVICE), torch.zeros(A,G,1,device=DEVICE))


def life(dna, p0, p1, p2, board, g, *, competition=None, social=None,
         switches=(24,), plastic=True, recurrent=True, heuristic=False, explore=True):
    # All simulated organisms, environment updates, mutations and measurements on CUDA.
    # Genomes are fixed during a lifetime; temporary synaptic changes are not inherited.
    # Shared-resource condition has identical total initial stock and renewal per arena
    # to the private-resource condition, but can reallocate stock across organisms.
    if competition is None: competition = (False,True,False,True)
    if social is None: social = (False,False,True,True)
    shared = torch.tensor(competition,device=DEVICE).view(A,1,1)
    comm = torch.tensor(social,device=DEVICE).view(A,1,1)
    ids = torch.arange(K,device=DEVICE)
    ac_ids = torch.arange(2*K,device=DEVICE)
    alive = torch.ones(A,G,N,device=DEVICE,dtype=torch.bool)
    energy = torch.full((A,G,N),5.0,device=DEVICE)
    food_sum = torch.zeros_like(energy)
    good = torch.zeros_like(energy)
    harvest_sum = torch.zeros_like(energy)
    early = torch.zeros_like(energy)
    late = torch.zeros_like(energy)
    probe_count = torch.zeros_like(energy)
    write_count = torch.zeros_like(energy)
    prev_action = torch.zeros(A,G,N,2*K,device=DEVICE)
    prev_food = torch.zeros_like(energy)
    prev_probe = torch.zeros_like(energy)
    prev_valid = torch.zeros_like(energy)
    prev_frac = torch.zeros_like(energy)
    h = torch.zeros(A,G,N,H,device=DEVICE)
    fast = torch.zeros(A,G,N,H,H,device=DEVICE)
    mask = active_mask(dna)
    nodes = dna['nodes']
    structural_cost = (0.0015*nodes.sum(-1) + 0.00015*mask.sum((-1,-2)))
    alpha = 0.12*torch.tanh(dna['alpha']).unsqueeze(-2)
    decay = (0.75+0.24*torch.sigmoid(dna['decay'])).unsqueeze(-2)
    wr = dna['wr']*mask
    private = torch.full((A,G,N,K),CAP,device=DEVICE)
    pool = torch.full((A,G,K),CAP*N,device=DEVICE)
    message, valid = (board[0].clone(),board[1].clone())
    # Heuristic baseline: EWMA of site quality estimated using the same food/probe
    # feedback available to networks. Periodic exploration and private-stock tracking.
    estimates = torch.full((A,G,N,K),0.85,device=DEVICE)
    estimate_stock = torch.full_like(estimates,CAP)
    regime = p0
    for t in range(STEPS):
        if t == switches[0]: regime = p1
        if len(switches)>1 and t == switches[1]: regime = p2
        q = values(regime)[None,:,None,:].expand(A,G,N,K)
        # Observations never include regime or actual resource quality directly.
        board_obs = (message*comm).unsqueeze(2).expand(A,G,N,M)
        board_valid = (valid*comm).unsqueeze(2).expand(A,G,N,1)
        obs = torch.cat((prev_action,prev_food.unsqueeze(-1),prev_probe.unsqueeze(-1),
                         prev_valid.unsqueeze(-1),prev_frac.unsqueeze(-1),
                         (energy/20).clamp(0,2).unsqueeze(-1),board_obs,board_valid,
                         torch.ones_like(board_valid)),dim=-1)
        oldh = h
        if heuristic:
            # Estimate direct observations without access to hidden state. Probe
            # observations are deliberately noisy; harvest quality is food/fraction.
            used = prev_action[...,:K].bool() & (prev_frac.unsqueeze(-1)>1e-5)
            seen = prev_action[...,K:].bool() & prev_valid.unsqueeze(-1).bool()
            obs_quality = torch.where(used, (prev_food/prev_frac.clamp_min(1e-5)).unsqueeze(-1),prev_probe.unsqueeze(-1))
            estimates = torch.where(used|seen,0.65*estimates+0.35*obs_quality,estimates)
            if t % 7 == 0:
                act = torch.full_like(energy,(t//7)%K+K,dtype=torch.long)
            else:
                act = (estimates*estimate_stock).argmax(-1)
            msg = torch.zeros(A,G,N,M,device=DEVICE)
            writes = torch.zeros_like(alive)
            cost = torch.full_like(energy,BASE_COST)
        else:
            # Evolved sparse topology, recurrent state, local reward-gated plasticity.
            recurrent_input = oldh if recurrent else torch.zeros_like(oldh)
            effective = wr + (fast if plastic else 0)
            h = torch.tanh(torch.matmul(obs.unsqueeze(-2),dna['wi']).squeeze(-2)
                           + torch.matmul(recurrent_input.unsqueeze(-2),effective).squeeze(-2)
                           + dna['b'])*nodes*alive.unsqueeze(-1)
            logits = torch.matmul(h.unsqueeze(-2),dna['wo']).squeeze(-2)
            # Small exploration noise uses common random numbers across conditions.
            if explore: logits = logits + 0.07*normal((1,G,N,O),g)
            act = logits[...,:2*K].argmax(-1)
            msg = torch.tanh(logits[...,2*K:2*K+M])
            writes = (logits[...,-1]>0.25)&alive&comm
            cost = BASE_COST + structural_cost
        harvest = (act<K)&alive
        inspect = (act>=K)&alive
        site = act%K
        demand = (site.unsqueeze(-1)==ids)&harvest.unsqueeze(-1)
        pool = (pool+RENEW*N).clamp_max(CAP*N)
        private = (private+RENEW).clamp_max(CAP)
        count = demand.sum(2)
        portion = (pool/count.clamp_min(1)).clamp_max(1)
        shared_frac = (portion.unsqueeze(2)*demand).sum(-1)
        private_frac = (private.clamp_max(1)*demand).sum(-1)
        frac = torch.where(shared,shared_frac,private_frac)
        pool = (pool-portion*count).clamp_min(0)
        private = (private-private.clamp_max(1)*demand).clamp_min(0)
        chosen_q = q.gather(-1,site.unsqueeze(-1)).squeeze(-1)
        food = chosen_q*frac
        # Costly inspection returns a noisy measurement of one site, not its rank.
        noise = normal((1,G,N),g)*0.12
        probe = (chosen_q+noise).clamp(0,1.8)*inspect
        costs = (cost+0.10*inspect+0.04*writes)*alive
        net = food-costs
        energy = (energy+net).clamp(0,100)
        food_sum += food
        good += (chosen_q>1.3)&harvest
        harvest_sum += harvest
        probe_count += inspect
        write_count += writes
        if t<12: early += net
        if t>=STEPS-12: late += net
        # Mean message of agents who elect to write; no automatic labels/teacher.
        wc = writes.sum(2,keepdim=True)
        new_msg = (msg*writes.unsqueeze(-1)).sum(2)/wc.clamp_min(1)
        message = torch.where(wc>0,new_msg,message)
        valid = torch.where(wc>0,torch.ones_like(valid),valid)
        if plastic and not heuristic:
            # Reward-gated local Hebbian rule. This rule family is prescribed;
            # only its coefficients, topology and network dynamics are evolved.
            hebb = oldh.unsqueeze(-1)*h.unsqueeze(-2)
            fast = (decay*fast + alpha*hebb*net.clamp(-1,1).unsqueeze(-1).unsqueeze(-1)).clamp(-1,1)*mask
        alive &= energy>0
        prev_action = (act.unsqueeze(-1)==ac_ids).float()*alive.unsqueeze(-1)
        prev_food,prev_probe,prev_valid,prev_frac = food,probe,inspect.float(),frac
        if heuristic:
            estimate_stock = (estimate_stock+RENEW).clamp_max(CAP)
            estimate_stock = (estimate_stock-estimate_stock*demand).clamp_min(0)
    met = {"energy": energy, "food": food_sum, "survival":alive.float(),
           "best_site":good/harvest_sum.clamp_min(1), "probes":probe_count,
           "writes":write_count,"early_net":early,"late_net":late,
           "nodes":nodes.sum(-1).float(),"edges":mask.sum((-1,-2)).float()}
    return met,(message*comm,valid*comm),regime


def summarize(m):
    return {k:[round(float(v),5) for v in x.mean((1,2)).tolist()] for k,x in m.items()}


def eval_suite(dna, seed):
    # Equal test conditions: entirely private resource pools; no social memory;
    # previously unseen permutations and two unexpected changes of productivity.
    # No selection, mutation, or teacher on this held-out test.
    g = generator(seed)
    p0,p1,p2 = perm(g),perm(g),perm(g)
    base = dict(competition=(False,)*A,social=(False,)*A,switches=(16,32),explore=False)
    results = {}
    for name,kwargs in [("solo",{}),("no_plastic",{"plastic":False}),("no_recurrence",{"recurrent":False,"plastic":False}),("heuristic",{"heuristic":True,"plastic":False})]:
        sync(); t=time.perf_counter()
        m,_,_ = life(dna,p0,p1,p2,empty_board(),generator(seed+1),**base,**kwargs)
        sync(); results[name] = {"metrics":summarize(m),"seconds":time.perf_counter()-t}
    # Cross-generational memory test: run first cohort; second cohort begins
    # from same regime and fresh individual brains, with identical private inputs
    # and shared-resource setting; only inherited board differs.
    first,b,end = life(dna,p0,p1,p2,empty_board(),generator(seed+2),explore=False)
    for name,board in [("inherited_board",b),("erased_board",empty_board())]:
        m,_,_ = life(dna,end,p2,p0,board,generator(seed+3),explore=False)
        results[name] = {"metrics":summarize(m)}
    return results


def print_eval(label, r):
    print(label,flush=True)
    for i,arm in enumerate(ARMS):
        x=r['solo']['metrics']; a=r['no_plastic']['metrics']; h=r['heuristic']['metrics']
        inherited=r['inherited_board']['metrics']['early_net'][i]
        erased=r['erased_board']['metrics']['early_net'][i]
        print(f"  {arm:20} solo_energy={x['energy'][i]:7.3f} food={x['food'][i]:7.3f} survival={x['survival'][i]:.3f} best_site={x['best_site'][i]:.3f} nodes={x['nodes'][i]:.1f} edges={x['edges'][i]:.1f} plastic_delta={x['energy'][i]-a['energy'][i]:+.3f} board_delta_early={inherited-erased:+.3f}",flush=True)
    print(f"  heuristic_solo_energy={h['energy'][0]:.3f} food={h['food'][0]:.3f}",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--generations',type=int,default=80)
    ap.add_argument('--seeds',type=int,default=3)
    ap.add_argument('--max-seconds',type=float,default=1800)
    args=ap.parse_args()
    if args.generations<1 or args.seeds<1 or args.max_seconds<=0: ap.error('positive arguments required')
    if not torch.cuda.is_available(): raise SystemExit('CUDA is required; no CPU fallback.')
    name=torch.cuda.get_device_name(0)
    if '3090' not in name: raise SystemExit(f'Expected RTX 3090 on cuda:0, got {name}.')
    print(f'{name}; torch {torch.__version__}; CUDA {torch.version.cuda}',flush=True)
    print(f'4 arms x {G*N} organisms; {STEPS} steps/life; {args.generations} generations; {args.seeds} seeds',flush=True)
    print('Metabolic cost is simulated, not measured GPU FLOPS. Teacher LLM is not included.',flush=True)
    start=time.perf_counter()
    report={'version':'v0.3','device':name,'torch':torch.__version__,'cuda':torch.version.cuda,
            'config':vars(args),'arms':ARMS,'seeds':[],'note':'Qualification only. Fixed neural substrate and plasticity family. No proof of novelty or open-ended intelligence.'}
    for s in range(args.seeds):
        if time.perf_counter()-start>=args.max_seconds: break
        g=generator(10000+s)
        dna=init(g)
        baseline=eval_suite(dna,900000+s)
        print_eval(f'Seed {s}: generation zero, held-out',baseline)
        board=empty_board(); p=perm(g); history=[]
        for gen in range(args.generations):
            if time.perf_counter()-start>=args.max_seconds: break
            next_p=perm(g)
            m,board,p=life(dna,p,next_p,next_p,board,g)
            rec=summarize(m); rec['generation']=gen+1; history.append(rec)
            if gen==0 or (gen+1)%10==0 or gen+1==args.generations:
                print(f'Seed {s} gen {gen+1}/{args.generations}: '+ ' | '.join(f'{a}: E={rec["energy"][i]:.2f}, W={rec["writes"][i]:.1f}' for i,a in enumerate(ARMS)),flush=True)
            # Select before evaluation only if a further generation will be evaluated.
            if gen+1<args.generations and time.perf_counter()-start<args.max_seconds:
                dna=evolve(dna,m['energy'],g)
        final=eval_suite(dna,900000+s)
        print_eval(f'Seed {s}: final, same held-out worlds',final)
        report['seeds'].append({'seed':s,'generations_completed':len(history),'initial':baseline,'final':final,'training':history})
    sync(); report['elapsed_seconds']=time.perf_counter()-start
    complete=len(report['seeds'])==args.seeds and all(x['generations_completed']==args.generations for x in report['seeds'])
    # A conservative gate; no claims of statistical significance from 3 seeds.
    # The full treatment must improve solo generalization vs both single-factor
    # controls and the hand-written heuristic, and carry useful information.
    checks=[]
    for x in report['seeds']:
        f=x['final']; initial=x['initial']; e=f['solo']['metrics']['energy']; zero=initial['solo']['metrics']['energy']
        board_gain=f['inherited_board']['metrics']['early_net'][3]-f['erased_board']['metrics']['early_net'][3]
        checks.append({'full_vs_initial':e[3]-zero[3], 'full_vs_controls':e[3]-max(e[:3]),
                       'full_vs_heuristic':e[3]-f['heuristic']['metrics']['energy'][3],
                       'board_gain':board_gain,
                       'pass':e[3]>zero[3] and e[3]>max(e[:3]) and e[3]>=f['heuristic']['metrics']['energy'][3] and board_gain>0})
    report['gate_checks']=checks
    report['verdict']='FOLLOWUP_ONLY' if complete and all(x['pass'] for x in checks) else 'NO_GO_OR_INCOMPLETE'
    stamp=dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    path=Path(__file__).resolve().with_name(f'fuckit_v03_{stamp}.json')
    path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'{report["verdict"]}; {len(report["seeds"])}/{args.seeds} seeds; {report["elapsed_seconds"]:.1f}s',flush=True)
    print(f'Report: {path}',flush=True)
    print('No AGI claim. A pass justifies further controls, not scaling immediately.',flush=True)


if __name__=='__main__':
    with torch.inference_mode(): main()
