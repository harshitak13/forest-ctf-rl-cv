"""Imitation of the scripted oracle with DAgger (Phase 5e), true-state input only.

    python -m experiments.train_bc --obs privileged --priv-reds 5 --stage s3_full5v5 --seed 0

Why: on 5v5 PPO never discovers how to get past the red attackers that wait next
to blue's spawn, while the scripted oracle (experiments/baselines_eval.py) wins
~68% under the same rules. DAgger (Ross et al., 2011) trains the same recurrent
policy network as PPO to predict the oracle's action:

* iteration 0 plays the oracle's own actions; iteration i plays the learner's
  sampled action, except with probability beta_i = 0.5**i the oracle's; every
  visited state is labelled with the oracle's action and added to the data set;
* after each iteration the network is trained on all data so far (masked
  cross-entropy, LSTM unrolled over whole episodes, every agent a sequence).

The checkpoint has the PPO layout, so `train_ppo --init-from` can fine-tune it.
`--total-steps` counts environment steps collected, as for the RL runs; the
evaluation (held-out maps, both modes) is identical to every other method.
"""

from __future__ import annotations

import argparse
import random
import time

import numpy as np
import torch
from torch import nn

from .baselines_eval import OraclePolicy
from .common import (EVAL_FIELDS, CsvLog, add_common_args, dump_json, get_device, make_env, make_run_dir,
                     method_label, run_metadata, set_seed, train_seed)
from .evaluation import evaluate, fmt
from .obs import make_adapter
from .train_dqn import load_init
from .train_ppo import RecurrentAC, RecurrentPolicy, masked_logits


def main() -> None:
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--iters", type=int, default=10, help="DAgger iterations")
    p.add_argument("--fit-epochs", type=int, default=3, help="passes over the aggregated data per iteration")
    p.add_argument("--batch-episodes", type=int, default=8)
    args = p.parse_args()
    if args.obs != "privileged":
        p.error("train_bc supports the true-state input only")
    lr = args.lr or 1e-3

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    device = get_device(args.device)
    adapter = make_adapter(args)
    env = make_env(args.stage, render=False)
    n = env.team_size
    label = method_label("bc", args.obs, args.variant)
    run_dir = make_run_dir(args.results_root, args.stage, label, args.seed, args.fixed_map_seed)
    dump_json(run_dir / "config.json", {**run_metadata(args), "label": label, "device": str(device)})
    print(f"[{label} seed={args.seed} stage={args.stage}] -> {run_dir}", flush=True)

    net = RecurrentAC(adapter.build_encoder(args.state_dim), args.state_dim).to(device)
    load_init(net, args.init_from)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    oracle = OraclePolicy(random.Random(args.seed))
    eval_log = CsvLog(run_dir / "eval.csv", EVAL_FIELDS)
    data = []  # per episode: obs (T, n, d), masks (T, n, A), labels (T, n)
    steps_per_iter = args.total_steps // args.iters
    step, episode, t0 = 0, 0, time.time()

    def collect(beta: float) -> int:
        nonlocal episode
        collected = 0
        net.eval()
        while collected < steps_per_iter:
            episode += 1
            raw, info = env.reset(seed=train_seed(args.seed, episode, args.fixed_map_seed))
            obs = adapter.reset(raw, env)
            hc = net.init_state(n, device)
            ep_obs, ep_mask, ep_lab = [], [], []
            done = False
            while not done:
                masks = np.asarray(info["blue_action_masks"], dtype=bool)
                lab = np.asarray(oracle.act(None, masks, env), dtype=np.int64)
                with torch.no_grad():
                    logits, _, hc = net.step(net.encoder(adapter.collate(obs, device)), hc)
                    own = torch.distributions.Categorical(logits=masked_logits(logits, masks)).sample().cpu().numpy()
                use_oracle = np.random.random(n) < beta
                act = np.where(use_oracle, lab, own)
                ep_obs.append(np.stack(obs))
                ep_mask.append(masks)
                ep_lab.append(lab)
                raw, _, terminated, truncated, info = env.step(act.tolist())
                obs = adapter.step(raw, env)
                done = bool(terminated or truncated)
                collected += 1
            data.append((np.stack(ep_obs).astype(np.float32), np.stack(ep_mask), np.stack(ep_lab)))
        net.train()
        return collected

    def fit() -> float:
        losses = []
        for _ in range(args.fit_epochs):
            order = np.random.permutation(len(data))
            for b in range(0, len(order), args.batch_episodes):
                loss = 0.0
                count = 0
                for i in order[b:b + args.batch_episodes]:
                    o, m, y = (torch.as_tensor(x, device=device) for x in data[i])
                    T = o.shape[0]
                    feats = net.encoder(o.view(T * n, -1)).view(T, n, -1)
                    hc = net.init_state(n, device)
                    logits = []
                    for t in range(T):
                        lg, _, hc = net.step(feats[t], hc)
                        logits.append(lg)
                    logits = masked_logits(torch.stack(logits), m.cpu().numpy())
                    legal = m.gather(-1, y.unsqueeze(-1)).squeeze(-1)  # skip labels the mask forbids
                    ce = nn.functional.cross_entropy(logits.view(T * n, -1), y.view(-1), reduction="none")
                    loss = loss + (ce * legal.view(-1).float()).sum()
                    count += int(legal.sum())
                loss = loss / max(1, count)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.detach()))
        return float(np.mean(losses))

    def run_eval(log: CsvLog, episodes: int) -> None:
        net.eval()
        for mode, greedy in (("stochastic", False), ("greedy", True)):
            res = evaluate(env, adapter, RecurrentPolicy(net, adapter, device, greedy), episodes,
                           args.fixed_map_seed, step, mode)
            log.write(res)
            print(fmt(res), flush=True)
        net.train()

    for it in range(args.iters):
        beta = 1.0 if it == 0 else 0.5 ** it
        step += collect(beta)
        loss = fit()
        print(f"iter {it} beta={beta:.3f} step={step} episodes={len(data)} loss={loss:.3f} "
              f"wall={time.time() - t0:.0f}s", flush=True)
        run_eval(eval_log, args.eval_episodes)
        torch.save({"model": net.state_dict(), "step": step}, run_dir / "checkpoints" / "last.pt")

    final_log = CsvLog(run_dir / "final_eval.csv", EVAL_FIELDS)
    run_eval(final_log, args.final_eval_episodes)
    final_log.close()
    (run_dir / "DONE").write_text(f"finished at step {step} in {time.time() - t0:.0f}s\n")
    print(f"done -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
