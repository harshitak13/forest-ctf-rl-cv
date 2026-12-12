"""Double-DQN for any observation adapter, with the Step-2 fixes.

    python -m experiments.train_dqn --obs privileged --stage s0_static --seed 0

Fixes vs. the old baselines/*/train.py:
  * only ``terminated`` ends bootstrapping - a 500-step timeout is NOT terminal
  * transitions taken while the agent is respawning (forced no-op) are skipped
  * budget is env steps, identical for every method
  * evaluation on held-out maps at epsilon=0 ("greedy") and 0.05 ("eps0.05")
"""

from __future__ import annotations

import argparse
import random
import time
from collections import deque
from typing import Any, List, Optional

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from baselines.cnn_baseline.dqn import DQNHead
from env.ctf_forest_multi import ACTION_COUNT

from .common import (EVAL_FIELDS, TRAIN_FIELDS, CsvLog, add_common_args, dump_json, get_device,
                     make_env, make_run_dir, method_label, run_metadata, set_seed, train_seed)
from .evaluation import Policy, evaluate, fmt
from .obs import make_adapter


class QNet(nn.Module):
    def __init__(self, encoder: nn.Module, state_dim: int):
        super().__init__()
        self.encoder = encoder
        self.head = DQNHead(state_dim, ACTION_COUNT)

    def forward(self, x):
        return self.head(self.encoder(x))


def masked_argmax(q: torch.Tensor, masks: np.ndarray) -> torch.Tensor:
    m = torch.as_tensor(np.asarray(masks, dtype=bool), device=q.device)
    return q.masked_fill(~m, -1e9).argmax(1)


class EpsGreedy(Policy):
    def __init__(self, net, adapter, device, epsilon: float):
        self.net, self.adapter, self.device, self.epsilon = net, adapter, device, epsilon

    def act(self, obs, masks, env) -> List[int]:
        explore = [random.random() < self.epsilon for _ in masks]
        greedy = [9] * len(masks)
        if not all(explore):  # skip the forward pass when every agent explores
            with torch.no_grad():
                greedy = masked_argmax(self.net(self.adapter.collate(obs, self.device)), masks).tolist()
        return [int(random.choice(np.flatnonzero(m).tolist() or [9])) if e else int(g)
                for e, g, m in zip(explore, greedy, masks)]


class Replay:
    def __init__(self, cap: int):
        self.buf: deque = deque(maxlen=cap)

    def add(self, *t) -> None:
        self.buf.append(t)

    def sample(self, n: int):
        return random.sample(self.buf, n)

    def __len__(self) -> int:
        return len(self.buf)


def load_init(net: nn.Module, path: Optional[str]) -> None:
    if not path:
        return
    state = torch.load(path, map_location="cpu")
    sd = state.get("model", state)
    missing, unexpected = net.load_state_dict(sd, strict=False)
    print(f"warm-start from {path} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--buffer-size", type=int, default=50_000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-starts", type=int, default=5_000)
    p.add_argument("--train-every", type=int, default=4)
    p.add_argument("--target-update", type=int, default=2_000)
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--eps-decay-steps", type=int, default=150_000)
    args = p.parse_args()
    lr = args.lr or 1e-4

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    device = get_device(args.device)
    adapter = make_adapter(args)
    env = make_env(args.stage, render=adapter.needs_render)
    label = method_label("dqn", args.obs, args.variant)
    run_dir = make_run_dir(args.results_root, args.stage, label, args.seed, args.fixed_map_seed)
    dump_json(run_dir / "config.json", {**run_metadata(args), "label": label, "device": str(device)})
    print(f"[{label} seed={args.seed} stage={args.stage}] -> {run_dir}  device={device}", flush=True)

    online = QNet(adapter.build_encoder(args.state_dim), args.state_dim).to(device)
    load_init(online, args.init_from)
    target = QNet(adapter.build_encoder(args.state_dim), args.state_dim).to(device)
    target.load_state_dict(online.state_dict())
    target.eval()
    opt = torch.optim.Adam(online.parameters(), lr=lr)
    replay = Replay(args.buffer_size)

    train_log = CsvLog(run_dir / "train_metrics.csv", TRAIN_FIELDS)
    eval_log = CsvLog(run_dir / "eval.csv", EVAL_FIELDS)
    t_start = time.time()

    def eps_at(step: int) -> float:
        frac = min(1.0, step / max(1, args.eps_decay_steps))
        return args.eps_start + frac * (args.eps_end - args.eps_start)

    def run_eval(step: int, n: int, log: CsvLog) -> None:
        online.eval()
        for mode, eps in (("greedy", 0.0), ("eps0.05", 0.05)):
            res = evaluate(env, adapter, EpsGreedy(online, adapter, device, eps), n,
                           args.fixed_map_seed, step, mode)
            log.write(res)
            print(fmt(res), flush=True)
        online.train()

    def learn() -> None:
        batch = replay.sample(args.batch_size)
        s, a, r, s2, d, m2 = zip(*batch)
        x, x2 = adapter.collate(s, device), adapter.collate(s2, device)
        a_t = torch.tensor(a, device=device)
        r_t = torch.tensor(r, dtype=torch.float32, device=device)
        d_t = torch.tensor(d, dtype=torch.float32, device=device)
        q = online(x).gather(1, a_t[:, None]).squeeze(1)
        with torch.no_grad():
            a2 = masked_argmax(online(x2), np.stack(m2))
            q2 = target(x2).gather(1, a2[:, None]).squeeze(1)
            y = r_t + args.gamma * (1.0 - d_t) * q2
        loss = F.smooth_l1_loss(q, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(online.parameters(), 10.0)
        opt.step()

    step, episode, next_eval = 0, 0, args.eval_every
    explorer = EpsGreedy(online, adapter, device, 1.0)
    while step < args.total_steps:
        episode += 1
        raw, info = env.reset(seed=train_seed(args.seed, episode, args.fixed_map_seed))
        obs = adapter.reset(raw, env)
        done = False
        ep_ret, ep_len, picked, won, tags, perc = 0.0, 0, False, False, 0, []
        outcome = "timeout"
        while not done:
            explorer.epsilon = eps_at(step)
            masks = info["blue_action_masks"]
            active = list(info["blue_active"])
            prev_timer = list(info["blue_respawn_timer"])
            actions = explorer.act(obs, masks, env)
            raw, rewards, terminated, truncated, info = env.step(actions)
            obs2 = adapter.step(raw, env)
            perc.append(adapter.last_ms)
            for i in range(env.team_size):
                if active[i]:  # skip forced no-ops while respawning
                    replay.add(obs[i], int(actions[i]), float(rewards[i]), obs2[i], float(terminated),
                               np.asarray(info["blue_action_masks"][i], dtype=bool))
            tags += sum(1 for b, a in zip(prev_timer, info["blue_respawn_timer"]) if b == 0 and a > 0)
            obs = obs2
            step += 1
            ep_len += 1
            ep_ret += float(sum(rewards))
            picked = picked or any(info["blue_carrying_flag"])
            done = bool(terminated or truncated)
            if terminated:
                won = max(rewards) > 0.5
                outcome = "blue_win" if won else "red_win"
            if step >= args.learning_starts and step % args.train_every == 0 and len(replay) >= args.batch_size:
                learn()
            if step % args.target_update == 0:
                target.load_state_dict(online.state_dict())
        train_log.write({
            "episode": episode, "global_step": step, "success": int(won), "picked_up": int(picked),
            "team_return": round(ep_ret, 4), "length": ep_len, "blue_tags_taken": tags, "outcome": outcome,
            "explore": round(eps_at(step), 4), "perception_ms": round(float(np.mean(perc)), 3),
            "wall_s": round(time.time() - t_start, 1),
        })
        if episode % 20 == 0:
            print(f"ep {episode} step {step} win={int(won)} ret={ep_ret:.2f} eps={eps_at(step):.3f} "
                  f"wall={time.time() - t_start:.0f}s", flush=True)
        if step >= next_eval:  # evaluate only at episode boundaries (env is shared)
            run_eval(step, args.eval_episodes, eval_log)
            torch.save({"model": online.state_dict(), "step": step}, run_dir / "checkpoints" / "last.pt")
            next_eval += args.eval_every

    torch.save({"model": online.state_dict(), "step": step}, run_dir / "checkpoints" / "last.pt")
    final_log = CsvLog(run_dir / "final_eval.csv", EVAL_FIELDS)
    run_eval(step, args.final_eval_episodes, final_log)
    final_log.close()
    (run_dir / "DONE").write_text(f"finished at step {step} in {time.time() - t_start:.0f}s\n")
    print(f"done -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
