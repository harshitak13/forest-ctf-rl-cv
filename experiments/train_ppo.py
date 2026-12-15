"""Recurrent PPO (shared encoder -> LSTM -> actor/critic) for any adapter.

    python -m experiments.train_ppo --obs graph --stage s0_static --seed 0

* One shared policy; each blue agent keeps its own LSTM state (parameter
  sharing, as in the DQN baselines).
* Truncation (timeout) bootstraps with V(s_T); only true termination stops it.
* Truncated-BPTT over fixed-length chunks with stored initial hidden states.
* Evaluated on held-out maps both "stochastic" (sample, the policy's natural
  mode) and "greedy" (argmax) - report both.

Phase 4 options (all off by default, so earlier runs are reproduced exactly):
* --augment       randomise the appearance of TRAINING frames (experiments/augment.py);
                  evaluation always uses clean frames.
* --critic central  MAPPO-style value function on the global state (experiments/marl.py);
                  the actor and therefore evaluation are unchanged.
* --team-reward   each blue agent is trained on the team-mean reward.
* --shaping potential  path-length potential shaping that also charges tags
                  (experiments/shaping.py); training only.
"""

from __future__ import annotations

import argparse
import time
from typing import List, Optional

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from env.ctf_forest_multi import ACTION_COUNT

from .common import (EVAL_FIELDS, TRAIN_FIELDS, CsvLog, add_common_args, dump_json, get_device,
                     make_env, make_run_dir, method_label, run_metadata, set_seed, train_seed)
from .augment import AugmentedAdapter
from .evaluation import Policy, evaluate, fmt
from .marl import CentralCritic, GlobalState
from .obs import make_adapter
from .shaping import PathPotential
from .train_dqn import load_init

NEG = -1e9


class RecurrentAC(nn.Module):
    def __init__(self, encoder: nn.Module, state_dim: int, hidden: int = 256):
        super().__init__()
        self.encoder = encoder
        self.hidden = hidden
        self.lstm = nn.LSTMCell(state_dim, hidden)
        self.pi = nn.Linear(hidden, ACTION_COUNT)
        self.v = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.zeros_(self.pi.bias)
        nn.init.orthogonal_(self.v.weight, 1.0)
        nn.init.zeros_(self.v.bias)

    def init_state(self, n: int, device) -> tuple:
        z = torch.zeros(n, self.hidden, device=device)
        return (z, z.clone())

    def step(self, feats: torch.Tensor, hc: tuple):
        h, c = self.lstm(feats, hc)
        return self.pi(h), self.v(h).squeeze(-1), (h, c)


def masked_logits(logits: torch.Tensor, masks) -> torch.Tensor:
    m = torch.as_tensor(np.asarray(masks, dtype=bool), device=logits.device)
    return logits.masked_fill(~m, NEG)


class RecurrentPolicy(Policy):
    def __init__(self, net: RecurrentAC, adapter, device, greedy: bool):
        self.net, self.adapter, self.device, self.greedy = net, adapter, device, greedy
        self.hc = None

    def reset(self, n_agents: int) -> None:
        self.hc = self.net.init_state(n_agents, self.device)

    def act(self, obs, masks, env) -> List[int]:
        with torch.no_grad():
            logits, _, self.hc = self.net.step(self.net.encoder(self.adapter.collate(obs, self.device)), self.hc)
            logits = masked_logits(logits, masks)
            a = logits.argmax(-1) if self.greedy else Categorical(logits=logits).sample()
        return a.tolist()


def main() -> None:
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--rollout", type=int, default=512, help="env steps per update")
    p.add_argument("--chunk", type=int, default=32, help="BPTT length")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--bc-coef", type=float, default=0.0,
                   help="Phase 5e: + coef * cross-entropy to the scripted oracle's action on the visited "
                        "states (keeps an imitation-initialised policy from forgetting); 0 = plain PPO")
    args = p.parse_args()
    lr = args.lr or 2.5e-4
    if args.rollout % args.chunk:
        p.error("--rollout must be a multiple of --chunk")
    if args.augment and args.obs == "privileged":
        p.error("--augment only applies to image inputs")

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    device = get_device(args.device)
    adapter = make_adapter(args)  # clean: used for every evaluation
    train_adapter = AugmentedAdapter(adapter, args.seed) if args.augment else adapter
    env = make_env(args.stage, render=adapter.needs_render)
    n = env.team_size
    label = method_label("ppo", args.obs, args.variant)
    run_dir = make_run_dir(args.results_root, args.stage, label, args.seed, args.fixed_map_seed)
    dump_json(run_dir / "config.json", {**run_metadata(args), "label": label, "device": str(device)})
    print(f"[{label} seed={args.seed} stage={args.stage}] -> {run_dir}  device={device}", flush=True)

    net = RecurrentAC(adapter.build_encoder(args.state_dim), args.state_dim).to(device)
    load_init(net, args.init_from)
    potential = None
    if args.shaping == "potential":
        env.reward_shaping = False  # replaced below; task rewards and evaluation unchanged
        potential = PathPotential(args.shaping_scale)
    gstate = GlobalState(env) if args.critic == "central" else None
    critic = CentralCritic(gstate.dim, n).to(device) if gstate is not None else None
    params = list(net.parameters()) + (list(critic.parameters()) if critic is not None else [])
    opt = torch.optim.Adam(params, lr=lr, eps=1e-5)
    teacher = None
    if args.bc_coef > 0:
        if args.obs != "privileged":
            p.error("--bc-coef needs the true-state game (the oracle reads the env)")
        import random

        from .baselines_eval import OraclePolicy
        teacher = OraclePolicy(random.Random(args.seed))

    def central_values() -> torch.Tensor:
        """(n,) critic values for the env's current global state."""
        return critic.all_agents(torch.as_tensor(gstate(env), device=device))

    def save_ckpt() -> None:
        ck = {"model": net.state_dict(), "step": step}
        if critic is not None:
            ck["critic"] = critic.state_dict()
        torch.save(ck, run_dir / "checkpoints" / "last.pt")
    train_log = CsvLog(run_dir / "train_metrics.csv", TRAIN_FIELDS)
    eval_log = CsvLog(run_dir / "eval.csv", EVAL_FIELDS)
    t_start = time.time()

    def run_eval(step: int, episodes: int, log: CsvLog) -> None:
        net.eval()
        for mode, greedy in (("stochastic", False), ("greedy", True)):
            res = evaluate(env, adapter, RecurrentPolicy(net, adapter, device, greedy), episodes,
                           args.fixed_map_seed, step, mode)
            log.write(res)
            print(fmt(res), flush=True)
        net.train()

    # ---- episode state ---------------------------------------------------
    episode = 0
    ep = {}

    def new_episode():
        nonlocal episode
        episode += 1
        raw, info = env.reset(seed=train_seed(args.seed, episode, args.fixed_map_seed))
        ep.update(ret=0.0, len=0, picked=False, tags=0, perc=[])
        return train_adapter.reset(raw, env), info

    obs, info = new_episode()
    hc = net.init_state(n, device)
    start_flag = np.ones(n, dtype=np.float32)
    step, next_eval, entropy_running = 0, args.eval_every, 0.0

    while step < args.total_steps:
        # ---- collect a rollout of T steps ------------------------------------
        T = args.rollout
        buf_obs: List[list] = []
        buf_mask = np.zeros((T, n, ACTION_COUNT), dtype=bool)
        buf_act = np.zeros((T, n), dtype=np.int64)
        buf_logp = np.zeros((T, n), dtype=np.float32)
        buf_val = np.zeros((T, n), dtype=np.float32)
        buf_rew = np.zeros((T, n), dtype=np.float32)
        buf_done = np.zeros((T, n), dtype=np.float32)
        buf_start = np.zeros((T, n), dtype=np.float32)
        buf_h = torch.zeros(T, n, net.hidden)
        buf_c = torch.zeros(T, n, net.hidden)
        buf_g = np.zeros((T, gstate.dim), dtype=np.float32) if gstate is not None else None
        buf_lab = np.zeros((T, n), dtype=np.int64)
        pending_eval = False
        for t in range(T):
            masks = np.asarray(info["blue_action_masks"], dtype=bool)
            mult = torch.as_tensor(1.0 - start_flag, device=device)[:, None]
            hc = (hc[0] * mult, hc[1] * mult)
            buf_h[t], buf_c[t] = hc[0].cpu(), hc[1].cpu()
            buf_start[t] = start_flag
            with torch.no_grad():
                logits, value, hc = net.step(net.encoder(adapter.collate(obs, device)), hc)
                if critic is not None:
                    buf_g[t] = gstate(env)
                    value = critic.all_agents(torch.as_tensor(buf_g[t], device=device))
                dist = Categorical(logits=masked_logits(logits, masks))
                action = dist.sample()
            if teacher is not None:
                buf_lab[t] = teacher.act(None, masks, env)
            prev_timer = list(info["blue_respawn_timer"])
            phi_before = potential.phi(env) if potential is not None else None
            raw, rewards, terminated, truncated, info = env.step(action.tolist())
            next_obs = train_adapter.step(raw, env)
            ep["perc"].append(train_adapter.last_ms)
            rew = np.asarray(rewards, dtype=np.float32)
            if potential is not None:  # training-only, see experiments/shaping.py
                rew = rew + potential.reward(phi_before, potential.phi(env))
            if args.tag_penalty:  # training-only: every tag costs the tagged agent a fixed amount
                tagged = [b == 0 and a > 0 for b, a in zip(prev_timer, info["blue_respawn_timer"])]
                rew = rew - args.tag_penalty * np.asarray(tagged, dtype=np.float32)
            if args.team_reward:  # shared credit: every agent learns from the team-mean reward
                rew = np.full_like(rew, rew.mean())
            if truncated and not terminated:  # timeout: bootstrap, don't treat as terminal
                with torch.no_grad():
                    if critic is not None:
                        v_next = central_values()
                    else:
                        _, v_next, _ = net.step(net.encoder(adapter.collate(next_obs, device)), hc)
                rew = rew + args.gamma * v_next.cpu().numpy()
            buf_obs.append(obs)
            buf_mask[t], buf_act[t] = masks, action.cpu().numpy()
            buf_logp[t] = dist.log_prob(action).cpu().numpy()
            buf_val[t], buf_rew[t] = value.cpu().numpy(), rew
            done = bool(terminated or truncated)
            buf_done[t] = float(done)
            ep["tags"] += sum(1 for b, a in zip(prev_timer, info["blue_respawn_timer"]) if b == 0 and a > 0)
            ep["ret"] += float(sum(rewards))
            ep["len"] += 1
            ep["picked"] = ep["picked"] or any(info["blue_carrying_flag"])
            step += 1
            if step >= next_eval:
                pending_eval = True
            if done:
                won = bool(terminated and max(rewards) > 0.5)
                train_log.write({
                    "episode": episode, "global_step": step, "success": int(won),
                    "picked_up": int(ep["picked"]), "team_return": round(ep["ret"], 4), "length": ep["len"],
                    "blue_tags_taken": ep["tags"],
                    "outcome": "blue_win" if won else ("red_win" if terminated else "timeout"),
                    "explore": round(entropy_running, 4),
                    "perception_ms": round(float(np.mean(ep["perc"])), 3),
                    "wall_s": round(time.time() - t_start, 1),
                })
                if episode % 20 == 0:
                    print(f"ep {episode} step {step} win={int(won)} ret={ep['ret']:.2f} "
                          f"entropy={entropy_running:.3f} wall={time.time() - t_start:.0f}s", flush=True)
                if pending_eval:  # evaluate at an episode boundary (env is shared)
                    run_eval(step, args.eval_episodes, eval_log)
                    save_ckpt()
                    while next_eval <= step:
                        next_eval += args.eval_every
                    pending_eval = False
                obs, info = new_episode()
                start_flag = np.ones(n, dtype=np.float32)
            else:
                obs = next_obs
                start_flag = np.zeros(n, dtype=np.float32)

        # ---- GAE ---------------------------------------------------------
        with torch.no_grad():
            mult = torch.as_tensor(1.0 - start_flag, device=device)[:, None]
            _, last_v, _ = net.step(net.encoder(adapter.collate(obs, device)), (hc[0] * mult, hc[1] * mult))
            if critic is not None:
                last_v = central_values()
            last_v = last_v.cpu().numpy()
        adv = np.zeros((T, n), dtype=np.float32)
        gae = np.zeros(n, dtype=np.float32)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else buf_val[t + 1]
            nonterm = 1.0 - buf_done[t]
            delta = buf_rew[t] + args.gamma * nv * nonterm - buf_val[t]
            gae = delta + args.gamma * args.gae_lambda * nonterm * gae
            adv[t] = gae
        ret = adv + buf_val

        # ---- PPO update over (chunk, agent) sequences -------------------
        L = args.chunk
        seqs = [(s, a) for s in range(0, T, L) for a in range(n)]
        n_mb = max(1, min(args.minibatches, len(seqs)))
        ents = []
        for _ in range(args.epochs):
            perm = np.random.permutation(len(seqs))
            for mb in np.array_split(perm, n_mb):
                chunk = [seqs[i] for i in mb]
                B = len(chunk)
                flat_obs = [buf_obs[s + k][a] for k in range(L) for (s, a) in chunk]  # time-major
                feats = net.encoder(adapter.collate(flat_obs, device)).view(L, B, -1)
                h = torch.stack([buf_h[s, a] for s, a in chunk]).to(device)
                c = torch.stack([buf_c[s, a] for s, a in chunk]).to(device)

                def take(arr):
                    return torch.as_tensor(np.stack([[arr[s + k, a] for (s, a) in chunk] for k in range(L)]),
                                           device=device)

                st, act, old_lp = take(buf_start), take(buf_act), take(buf_logp)
                adv_mb, ret_mb, msk = take(adv), take(ret), take(buf_mask)
                logits_seq, v_seq = [], []
                for k in range(L):
                    keep = (1.0 - st[k])[:, None]
                    lg, v, (h, c) = net.step(feats[k], (h * keep, c * keep))
                    logits_seq.append(lg)
                    v_seq.append(v)
                logits = masked_logits(torch.stack(logits_seq), msk.cpu().numpy())
                if critic is not None:
                    g_mb = torch.as_tensor(np.stack([[buf_g[s + k] for (s, _) in chunk] for k in range(L)]),
                                           device=device)
                    agent_mb = torch.as_tensor([[a for (_, a) in chunk]] * L, device=device)
                    values = critic(g_mb, agent_mb)
                else:
                    values = torch.stack(v_seq)
                dist = Categorical(logits=logits)
                lp = dist.log_prob(act)
                ent = dist.entropy().mean()
                a_n = (adv_mb - adv_mb.mean()) / (adv_mb.std() + 1e-8)
                ratio = torch.exp(lp - old_lp)
                pg = -torch.min(ratio * a_n, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * a_n).mean()
                vf = 0.5 * (ret_mb - values).pow(2).mean()
                loss = pg + args.vf_coef * vf - args.ent_coef * ent
                if teacher is not None:
                    loss = loss - args.bc_coef * dist.log_prob(take(buf_lab)).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, args.max_grad_norm)
                opt.step()
                ents.append(ent.item())
        entropy_running = float(np.mean(ents)) if ents else 0.0

    # Final evaluation needs an episode boundary: the env is simply reset.
    save_ckpt()
    final_log = CsvLog(run_dir / "final_eval.csv", EVAL_FIELDS)
    run_eval(step, args.final_eval_episodes, final_log)
    final_log.close()
    (run_dir / "DONE").write_text(f"finished at step {step} in {time.time() - t_start:.0f}s\n")
    print(f"done -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
