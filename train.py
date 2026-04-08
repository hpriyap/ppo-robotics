import os
import csv
import yaml
import argparse
import torch
import gymnasium as gym
import numpy as np

from ppo_agent import PPOAgent


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def make_env(env_id, seed):
    env = gym.make(env_id)
    env.reset(seed=seed)
    return env


def save_checkpoint(agent, timestep, cfg):
    os.makedirs(cfg["checkpoint_dir"], exist_ok=True)
    path = os.path.join(cfg["checkpoint_dir"], f"model_step_{timestep}.pt")
    torch.save({
        "timestep": timestep,
        "model_state": agent.net.state_dict(),
        "optimizer_state": agent.opt.state_dict(),
    }, path)
    print(f"  [checkpoint] saved → {path}")


def train(cfg):
    # ── setup ────────────────────────────────────────────────────────────────
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] using device: {device}")

    env       = make_env(cfg["env_id"], cfg["seed"])
    obs_dim   = env.observation_space.shape[0]
    act_dim   = (env.action_space.n
                 if hasattr(env.action_space, "n")
                 else env.action_space.shape[0])

    agent     = PPOAgent(obs_dim, act_dim, cfg)

    # resume from checkpoint if one is specified
    if cfg.get("resume_from"):
        ckpt = torch.load(cfg["resume_from"], map_location=device)
        agent.net.load_state_dict(ckpt["model_state"])
        agent.opt.load_state_dict(ckpt["optimizer_state"])
        start_timestep = ckpt["timestep"]
        print(f"[train] resumed from step {start_timestep}")
    else:
        start_timestep = 0

    # ── csv logger ───────────────────────────────────────────────────────────
    os.makedirs(cfg["results_dir"], exist_ok=True)
    log_path = os.path.join(cfg["results_dir"], "training_log.csv")
    log_file = open(log_path, "w", newline="")
    writer   = csv.writer(log_file)
    writer.writerow(["timestep", "episode", "episode_reward", "episode_length"])

    # ── training loop ────────────────────────────────────────────────────────
    obs, _       = env.reset()
    timestep     = start_timestep
    episode      = 0
    ep_reward    = 0.0
    ep_length    = 0

    while timestep < cfg["max_timesteps"]:

        # ── collect one rollout ──────────────────────────────────────────────
        for _ in range(cfg["rollout_steps"]):
            action, log_prob, value = agent.select_action(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.buffer.store(obs, action, log_prob, reward, value, float(done))

            obs        = next_obs
            ep_reward += reward
            ep_length += 1
            timestep  += 1

            if done:
                episode += 1
                print(f"  ep {episode:4d} | steps {timestep:8d} | reward {ep_reward:8.2f}")
                writer.writerow([timestep, episode, ep_reward, ep_length])
                log_file.flush()
                obs, _    = env.reset()
                ep_reward = 0.0
                ep_length = 0

        # ── bootstrap value at rollout end ───────────────────────────────────
        with torch.no_grad():
            _, last_value = agent.net(torch.FloatTensor(obs).to(device))

        # ── update the network ───────────────────────────────────────────────
        agent.update(last_value.item())

        # ── checkpoint ───────────────────────────────────────────────────────
        if timestep % cfg["save_every"] == 0:
            save_checkpoint(agent, timestep, cfg)

    # ── done ─────────────────────────────────────────────────────────────────
    save_checkpoint(agent, timestep, cfg)
    log_file.close()
    env.close()
    print(f"\n[train] finished. log → {log_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ppo_config.yaml")
    args   = parser.parse_args()
    cfg    = load_config(args.config)
    train(cfg)
