"""Crafter pilot: matched recurrent PPO vs differentiable fast synapses.
Official Crafter CPU simulator; all policy inference and optimisation on RTX 3090.
Not an official leaderboard run, no evolution, culture or LLM teacher yet.
References: https://github.com/danijar/crafter ; https://proceedings.mlr.press/v80/miconi18a.html
"""
import argparse
import datetime as dt
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

H = 64
A = 17

class Brain(nn.Module):
    def __init__(self, plastic):
        super().__init__()
        self.plastic = plastic
        self.encoder = nn.Sequential(nn.Conv2d(3, 16, 5, 4), nn.ReLU(),
                                     nn.Conv2d(16, 32, 3, 2), nn.ReLU(),
                                     nn.Flatten(), nn.Linear(32*7*7, 64), nn.Tanh())
        self.inp = nn.Linear(64 + A + 1, H)
        self.rec = nn.Linear(H, H, bias=False)
        self.alpha = nn.Parameter(torch.full((H, H), 0.1))
        self.mod = nn.Linear(H, 1)
        self.actor = nn.Linear(H, A)
        self.critic = nn.Linear(H, 1)
        nn.init.orthogonal_(self.rec.weight, 0.8)
        nn.init.orthogonal_(self.actor.weight, 0.01)

    def initial(self, n, device):
        return (torch.zeros(n, H, device=device), torch.zeros(n, H, H, device=device))

    def tick(self, obs, pa, pr, state, reset, disable=False):
        h, mem = state
        keep = 1.0 - reset.float()
        h = h * keep[:, None]
        mem = mem * keep[:, None, None]
        x = self.encoder(obs.permute(0, 3, 1, 2).float() / 255.0)
        v = self.inp(torch.cat((x, nn.functional.one_hot(pa, A).float()*keep[:, None],
                               pr[:, None]*keep[:, None]), -1)) + self.rec(h)
        if self.plastic and not disable:
            v = v + torch.bmm(mem * self.alpha.tanh(), h.unsqueeze(-1)).squeeze(-1)
        newh = v.tanh()
        if self.plastic and not disable:
            # Local, bounded, reward-conditioned fast synaptic state; no inference-time SGD.
            rate = 0.1 * torch.sigmoid(self.mod(newh))
            target = newh.unsqueeze(-1) * h.unsqueeze(-2)
            mem = (1-rate[:, :, None])*mem + rate[:, :, None]*target
        return self.actor(newh), self.critic(newh).squeeze(-1), (newh, mem)


def as_obs(x, device):
    return torch.as_tensor(np.stack(x), dtype=torch.uint8, device=device)

class Worlds:
    def __init__(self, crafter, seeds, device, length):
        self.envs = [crafter.Env(seed=int(seed), length=length) for seed in seeds]
        self.device = device
        self.obs = as_obs([e.reset() for e in self.envs], device)
        self.done = torch.ones(len(seeds), dtype=torch.bool, device=device)
        self.pa = torch.zeros(len(seeds), dtype=torch.long, device=device)
        self.pr = torch.zeros(len(seeds), device=device)
        self.completed = []

    def step(self, actions):
        frames, rewards, done = [], [], []
        for env, act in zip(self.envs, actions.tolist()):
            o, r, d, info = env.step(int(act))
            if d:
                self.completed.append({k: int(v > 0) for k,v in info['achievements'].items()})
                o = env.reset()
            frames.append(o); rewards.append(r); done.append(d)
        self.obs = as_obs(frames, self.device)
        self.pa = actions
        self.pr = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        self.done = torch.tensor(done, dtype=torch.bool, device=self.device)
        return self.pr, self.done

class Learner:
    def __init__(self, crafter, plastic, seed, args, device):
        torch.manual_seed(seed)
        self.device = device
        self.net = Brain(plastic).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=3e-4, eps=1e-5)
        self.world = Worlds(crafter, range(seed*10000+100,seed*10000+100+args.envs), device, args.life)
        self.state = self.net.initial(args.envs, device)
        self.steps = 0
        self.seconds = 0.0
        self.horizon = args.horizon
        self.epochs = args.epochs

    def update(self):
        torch.cuda.synchronize(); start = time.perf_counter()
        w, net = self.world, self.net
        oldstate = tuple(x.detach().clone() for x in self.state)
        obs=[]; pa=[]; pr=[]; resets=[]; actions=[]; vals=[]; logps=[]; rewards=[]; dones=[]
        with torch.no_grad():
            for _ in range(self.horizon):
                obs.append(w.obs); pa.append(w.pa); pr.append(w.pr); resets.append(w.done)
                logits, value, self.state = net.tick(w.obs,w.pa,w.pr,self.state,w.done)
                dist = Categorical(logits=logits)
                action = dist.sample()
                actions.append(action); vals.append(value); logps.append(dist.log_prob(action))
                reward, done = w.step(action)
                rewards.append(reward); dones.append(done)
            _, nextv, _ = net.tick(w.obs,w.pa,w.pr,self.state,w.done)
            advantage=[]; gae=torch.zeros_like(nextv)
            for i in reversed(range(self.horizon)):
                live = (~dones[i]).float()
                delta = rewards[i] + 0.99*nextv*live - vals[i]
                gae = delta + 0.99*0.95*live*gae
                advantage.append(gae); nextv = vals[i]
            advantage = torch.stack(advantage[::-1]); target = advantage + torch.stack(vals)
            adv = (advantage-advantage.mean())/(advantage.std(unbiased=False)+1e-8)
            oldlog = torch.stack(logps)
        # Recompute entire short recurrent sequence from the same boundary state.
        for _ in range(self.epochs):
            state = oldstate
            newlog=[]; newvalue=[]; entropy=[]
            for i in range(self.horizon):
                logits, value, state = net.tick(obs[i],pa[i],pr[i],state,resets[i])
                dist = Categorical(logits=logits)
                newlog.append(dist.log_prob(actions[i])); newvalue.append(value); entropy.append(dist.entropy())
            ratio = (torch.stack(newlog)-oldlog).exp()
            loss = -torch.minimum(ratio*adv, ratio.clamp(0.8,1.2)*adv).mean()
            loss += 0.5*(torch.stack(newvalue)-target).square().mean() - 0.01*torch.stack(entropy).mean()
            self.opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),0.5); self.opt.step()
        self.state = tuple(x.detach() for x in self.state)
        self.steps += self.horizon * len(w.envs)
        torch.cuda.synchronize(); self.seconds += time.perf_counter()-start
        return float(torch.stack(rewards).mean().item()), float(loss.item())

@torch.no_grad()
def evaluate(crafter, net, seeds, device, length, disable=False):
    results=[]; start=time.perf_counter()
    for seed in seeds:
        env=crafter.Env(seed=int(seed),length=length)
        obs=as_obs([env.reset()],device)
        state=net.initial(1,device) if net is not None else None
        pa=torch.zeros(1,dtype=torch.long,device=device); pr=torch.zeros(1,device=device)
        reset=torch.ones(1,dtype=torch.bool,device=device)
        torch.manual_seed(int(seed)+719)
        total=0.; ticks=0
        while True:
            if net is None:
                action=torch.randint(A,(1,),device=device)
            else:
                logits,_,state=net.tick(obs,pa,pr,state,reset,disable=disable)
                action=Categorical(logits=logits).sample()
            o,r,done,info=env.step(int(action.item()))
            total+=r; ticks+=1
            if done:
                results.append(dict(seed=int(seed),steps=ticks,reward=float(total),
                                    achievements={k:int(v>0) for k,v in info['achievements'].items()}))
                break
            obs=as_obs([o],device); pa=action
            pr=torch.tensor([r],dtype=torch.float32,device=device); reset=torch.zeros_like(reset)
    rates={k:float(np.mean([row['achievements'][k] for row in results])) for k in results[0]['achievements']}
    score=math.expm1(sum(math.log1p(100*v) for v in rates.values())/len(rates))
    return dict(mean_reward=float(np.mean([r['reward'] for r in results])),
                mean_achievements=float(sum(rates.values())),score=score,success_rates=rates,
                seconds=time.perf_counter()-start,episodes=results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--envs',type=int,default=8)
    p.add_argument('--horizon',type=int,default=32)
    p.add_argument('--rounds',type=int,default=24)
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--life',type=int,default=512)
    p.add_argument('--eval-episodes',type=int,default=8)
    p.add_argument('--train-seconds',type=float,default=600)
    args=p.parse_args()
    if min(args.envs,args.horizon,args.rounds,args.epochs,args.life,args.eval_episodes)<=0:
        p.error('all count arguments must be positive')
    if not torch.cuda.is_available() or '3090' not in torch.cuda.get_device_name(0):
        raise SystemExit('RTX 3090 CUDA required. No CPU training fallback.')
    import crafter
    device=torch.device('cuda:0')
    torch.set_float32_matmul_precision('high')
    print(torch.cuda.get_device_name(0),torch.__version__,torch.version.cuda,flush=True)
    print('CRAFTER PILOT; CPU environment only; CUDA learning and inference; paired sample budgets; not leaderboard protocol.',flush=True)
    t0=time.perf_counter()
    learners={k:Learner(crafter,plastic,args.seed,args,device) for k,plastic in [('recurrent',False),('plastic',True)]}
    print('Trainable parameters:',sum(p.numel() for p in learners['plastic'].net.parameters()),flush=True)
    rounds=0
    for i in range(args.rounds):
        if i and time.perf_counter()-t0>=args.train_seconds: break
        # Alternate update order; finish both before checking elapsed time.
        order=list(learners) if i%2==0 else list(reversed(learners))
        for j,key in enumerate(order):
            torch.manual_seed(args.seed*1000000+1000+i)
            r,loss=learners[key].update()
            print(f'round {i+1}/{args.rounds} {key:10s} steps={learners[key].steps} reward/step={r:.4f} loss={loss:.4f}',flush=True)
        rounds+=1
    out=Path('fuckit_v05_runs')/dt.datetime.now().strftime('%Y%m%d_%H%M%S_crafter')
    out.mkdir(parents=True,exist_ok=True)
    for key,l in learners.items():
        torch.save({'model':l.net.state_dict(),'optimizer':l.opt.state_dict(),'args':vars(args),'plastic':l.net.plastic},out/f'{key}.pt')
    seeds=[1_000_000_000+args.seed*1000+i for i in range(args.eval_episodes)]
    report={'args':vars(args),'rounds':rounds,'training':{k:{'steps':l.steps,'seconds':l.seconds,'completed_lives':len(l.world.completed)} for k,l in learners.items()},'evaluation':{}}
    print('HELD-OUT; same world seeds for all variants; checkpoints frozen.',flush=True)
    for name,net,disable in [('random',None,False),('recurrent',learners['recurrent'].net,False),('plastic',learners['plastic'].net,False),('plastic_disabled',learners['plastic'].net,True)]:
        result=evaluate(crafter,net,seeds,device,args.life,disable)
        report['evaluation'][name]=result
        print(f'{name:17s} score={result["score"]:.3f} mean_achievements={result["mean_achievements"]:.3f} reward={result["mean_reward"]:.3f} seconds={result["seconds"]:.2f}',flush=True)
        (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('PILOT_COMPLETE; no automatic GO; single seed and short budget are not evidence of superiority.',flush=True)
    print('Report:',out/'report.json',flush=True)

if __name__=='__main__':
    main()
